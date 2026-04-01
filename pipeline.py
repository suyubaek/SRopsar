import os
from datetime import datetime
from datetime import timedelta
import random
import logging

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm import tqdm
import wandb

from model import Model
from loss_function import CombinedLoss, WeightedBCELoss
from dataprocess import get_loaders
from config import config
from metrics import calculate_metrics
from message2lark import send_message
from visualization import create_sample_images
import cv2

#加强对于边界的学习
def get_boundary(mask, dilation_kernel_size=3):
    boundaries = []
    kernel = np.ones((dilation_kernel_size, dilation_kernel_size), np.uint8)

    mask_np = mask.squeeze(1).cpu().numpy().astype(np.uint8)

    for i in range(mask_np.shape[0]):
        img = mask_np[i]
        bin_img = (img > 0).astype(np.uint8)

        dilation = cv2.dilate(bin_img, kernel, iterations=1)
        erosion = cv2.erode(bin_img, kernel, iterations=1)
        boundary = dilation - erosion
        boundaries.append(boundary)

    boundaries = np.stack(boundaries, axis=0)  # (B, H, W)
    boundaries = torch.from_numpy(boundaries).float().unsqueeze(1)  # (B, 1, H, W)
    return boundaries


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_checkpoint(model, optimizer, epoch, iou, path):
    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_iou": iou,
    }
    torch.save(state, path)


def train_one_epoch(model, train_loader, optimizer, loss_fc, loss_bd_fc, device, epoch):
    model.train()
    total_loss = 0.0
    total_loss_seg, total_loss_dice, total_loss_bce, total_loss_lovasz = 0.0, 0.0, 0.0, 0.0
    total_loss_bd = 0.0
    iou, precision, recall, f1 = 0.0, 0.0, 0.0, 0.0

    monitor_stats = {}

    pbar = tqdm(train_loader, desc=f"Training Epoch {epoch}")
    for batch_idx, batch in enumerate(pbar):
        opt_imgs, sar_imgs, labels, _ = batch  # Unpack tuple from dataprocess.py

        sar_imgs = sar_imgs.to(device)
        opt_imgs = opt_imgs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        # Input Health Check
        input_stats = {
            "Check/input_opt_mean": opt_imgs.data.mean().item(),
            "Check/input_opt_std": opt_imgs.data.std().item(),
            "Check/input_opt_min": opt_imgs.data.min().item(),
            "Check/input_opt_max": opt_imgs.data.max().item(),
            "Check/input_sar_mean": sar_imgs.data.mean().item(),
            "Check/input_sar_std": sar_imgs.data.std().item(),
        }

        outputs, boundary_logits, stats, _ = model(opt_imgs, sar_imgs, return_stats=True)

        loss_seg, loss_dice, loss_bce, loss_lovasz = loss_fc(outputs, labels)

        boundary_targets = get_boundary(labels).to(device)
        loss_bd = loss_bd_fc(boundary_logits, boundary_targets)
        #bdloss不参与参数更新
        lambda_bd = 0.0
        loss = loss_seg + lambda_bd * loss_bd

        loss.backward()

        # [SCHEME_A] 仅监控 ViT 分支的梯度范数；LR 编码不再区分 SAR/OPT
        vit_grads = [p.grad for p in model.transformer.parameters() if p.grad is not None]
        vit_norm = torch.norm(torch.stack([torch.norm(g.detach(), 2) for g in vit_grads]), 2).item() if vit_grads else 0.0

        optimizer.step()

        total_loss += loss.item()
        total_loss_seg += loss_seg.item()
        total_loss_dice += loss_dice.item()
        total_loss_bce += loss_bce.item()
        total_loss_lovasz += loss_lovasz.item()
        total_loss_bd += loss_bd.item()

        all_stats = {**stats, **input_stats}
        for k, v in all_stats.items():
            if k.endswith("_raw"):
                monitor_stats[k] = v.detach().cpu()
            else:
                val = v.item() if isinstance(v, torch.Tensor) else v
                monitor_stats[k] = monitor_stats.get(k, 0.0) + val

        monitor_stats["grad_norm/vit"] = monitor_stats.get("grad_norm/vit", 0.0) + vit_norm

        outputs = outputs.detach().cpu()
        labels = labels.cpu()
        #4个指标
        cur_iou, cur_precision, cur_recall, cur_f1 = calculate_metrics(outputs, labels)
        iou += cur_iou
        precision += cur_precision
        recall += cur_recall
        f1 += cur_f1

        pbar.set_postfix(
            {
                "Loss": f"{loss.item():.4f}",
                "Seg": f"{loss_seg.item():.4f}",
                "Bd": f"{loss_bd.item():.4f}",
                "Avg": f"{total_loss / (batch_idx + 1):.4f}",
            }
        )

    num_batches = len(train_loader)
    avg_loss = total_loss / num_batches
    avg_loss_seg = total_loss_seg / num_batches
    avg_loss_dice = total_loss_dice / num_batches
    avg_loss_bce = total_loss_bce / num_batches
    avg_loss_lovasz = total_loss_lovasz / num_batches
    avg_loss_bd = total_loss_bd / num_batches
    iou /= num_batches
    precision /= num_batches
    recall /= num_batches
    f1 /= num_batches

    for k in monitor_stats:
        if not k.endswith("_raw"):
            monitor_stats[k] /= num_batches

    return avg_loss, avg_loss_seg, avg_loss_dice, avg_loss_bce, avg_loss_lovasz, avg_loss_bd, iou, precision, recall, f1, monitor_stats


def validate(model, val_loader, loss_fc, device, epoch):
    model.eval()
    total_loss = 0.0
    iou, precision, recall, f1 = 0.0, 0.0, 0.0, 0.0

    with torch.no_grad():
        pbar = tqdm(val_loader, desc=f"Validation Epoch {epoch}")
        for batch_idx, batch in enumerate(pbar):
            opt_imgs, sar_imgs, labels, _ = batch  # Unpack tuple

            sar_imgs = sar_imgs.to(device)
            opt_imgs = opt_imgs.to(device)
            labels = labels.to(device)

            outputs, _, _, _ = model(opt_imgs, sar_imgs)
            loss, _, _, _ = loss_fc(outputs, labels)

            total_loss += loss.item()

            outputs = outputs.detach().cpu()
            labels = labels.cpu()
            cur_iou, cur_precision, cur_recall, cur_f1 = calculate_metrics(outputs, labels)
            iou += cur_iou
            precision += cur_precision
            recall += cur_recall
            f1 += cur_f1

            pbar.set_postfix(
                {
                    "Loss": f"{loss.item():.4f}",
                    "Avg": f"{total_loss / (batch_idx + 1):.4f}",
                }
            )

    avg_loss = total_loss / len(val_loader)
    iou /= len(val_loader)
    precision /= len(val_loader)
    recall /= len(val_loader)
    f1 /= len(val_loader)

    return avg_loss, iou, precision, recall, f1


def main():
    # 设置随机种子
    set_seed(config["seed"])
    # 设置计算设备
    device = torch.device(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

    # W&B实验看板初始化
    exp_tags = ["BD", "WaterSeg", "Mymodel"]
    experiment_name = f"{config['model_name']}_{datetime.now().strftime('%m%d')}_{exp_tags[0]}"
    wandb.init(
        project="opSAR_WaterSeg_S12",
        name=experiment_name,
        config=config,
        tags=exp_tags,
        notes=("不加bd_loss" \
        "保留全部数据"\
        "损失函数：Dice（0.6） + BCE（0.4） 混合损失"\
        ),
    )

    try:
        train_loader, val_loader, test_loader, vis_loader = get_loaders(
            data_dir=config["data_root"],
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
            neg_sample_ratio=config["neg_sample_ratio"],
            seed=config["seed"],
            preload=config["preload"],
            global_sample_ratio=config.get("global_sample_ratio", 1.0),
            # [SCHEME_A] 通过 config["use_sar"] 控制是否在本次实验中真正使用 S1
            use_sar=config.get("use_sar", True),
        )

        # 模型初始化
        model = Model(
            num_classes=config["num_classes"],
            sar_channels=config["sar_channels"],
            optical_channels=config["opt_channels"],
            vis=True,
        )
        model = model.to(device)

        # 加载预训练权重
        if config.get("weights_path_vit"):
            vit_config_path = config["weights_path_vit"]
            if os.path.isabs(vit_config_path):
                weights_path = vit_config_path
            else:
                hub_dir = torch.hub.get_dir()
                weights_path = os.path.join(hub_dir, "checkpoints", vit_config_path)

            if not os.path.exists(weights_path):
                logging.info(f"ViT weights not found at {weights_path}, attempting to download...")
                try:
                    # Generic URL for ViT-B/16 (ImageNet-21k)
                    url = "https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_16.npz"
                    #url="https://dl.fbaipublicfiles.com/deit/deit_small_patch16_224-cd65a155.pth"
                    import wget

                    os.makedirs(os.path.dirname(weights_path), exist_ok=True)
                    wget.download(url, weights_path)
                    logging.info(f"\nDownloaded weights to {weights_path}")
                except Exception as e:
                    logging.warning(f"Failed to download ViT weights: {e}. Training will proceed from scratch.")

            if os.path.exists(weights_path):
                model.load_weight(config.get("weights_path_resnet"), weights_path)

        wandb.watch(model, log="all", log_freq=100)

        # 优化器和学习率调度器
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config["learning_rate"],
            weight_decay=config["weight_decay"],
        )
        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=config["warmup_epochs"],
        )
        #还有余弦退火
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=config["num_epochs"] - config["warmup_epochs"],
            eta_min=config["min_lr"],
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[config["warmup_epochs"]],
        )

        # 创建检查点目录
        # checkpoint_dir = os.path.join("/home/rove/ThesisExp2026/checkpoints", experiment_name)
        checkpoint_dir = os.path.join("/mnt/data1/suyubaek/checkpoints", experiment_name)
        os.makedirs(checkpoint_dir, exist_ok=True)

        # 本地日志配置
        local_log_path = os.path.join(checkpoint_dir, "train_log.txt")
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s: %(message)s",
            handlers=[
                logging.FileHandler(local_log_path, encoding="utf-8"),
                logging.StreamHandler(),
            ],
        )

        logging.info(f"实验开始: {experiment_name}")
        start_time = datetime.now()
        send_message(
            title=f"实验开始: {experiment_name}",
            content=(
                f"开始时间: {start_time.strftime('%Y-%m-%d %H:%M')}\n \
                模型: {config['model_name']}\n \
                训练轮数: {config['num_epochs']}\n \
                学习率: {config['learning_rate']}\n"
            ),
        )

        # 损失函数
        loss_fc = CombinedLoss(dice_weight=0.6, bce_weight=0.4, lovasz_weight=0.0)
        loss_bd_fc = WeightedBCELoss(pos_weight=10.0)

        # 训练循环
        best_iou, report_iou = 0.0, 0.0
        best_precision, best_recall, best_f1 = 0.0, 0.0, 0.0
        best_epoch = -1
        best_model_path = os.path.join(checkpoint_dir, "best_model.pth")

        for epoch in range(config["num_epochs"]):
            (
                train_loss,
                train_loss_seg,
                train_loss_dice,
                train_loss_bce,
                train_loss_lovasz,
                train_loss_bd,
                train_iou,
                train_precision,
                train_recall,
                train_f1,
                train_stats,
            ) = train_one_epoch(model, train_loader, optimizer, loss_fc, loss_bd_fc, device, epoch + 1)

            val_loss, val_iou, val_precision, val_recall, val_f1 = validate(model, val_loader, loss_fc, device, epoch + 1)

            scheduler.step()

            # 使用 wandb.log 记录训练和验证指标
            log_dict = {
                "Comparison Board/IoU": val_iou,
                "Comparison Board/F1": val_f1,
                "Comparison Board/Precision": val_precision,
                "Comparison Board/Recall": val_recall,
                "Train_info/Precision/Train": train_precision, #加上看指标
                "Train_info/Recall/Train": train_recall,
                "Train_info/Loss/Train": train_loss,
                "Train_info/Loss/Seg": train_loss_seg,
                "Train_info/Loss/Dice": train_loss_dice,
                "Train_info/Loss/BCE": train_loss_bce,
                "Train_info/Loss/Lovasz": train_loss_lovasz,
                "Train_info/Loss/Boundary": train_loss_bd,
                "Train_info/Loss/Val": val_loss,
                "Train_info/IoU/Train": train_iou,
                "Train_info/IoU/Val": val_iou,
                "Train_info/F1/Train": train_f1,
                "Train_info/F1/Val": val_f1,
                "Train_info/Learning_Rate": optimizer.param_groups[0]["lr"],
                "Train_info/Epoch": epoch + 1,
            }
            for k, v in train_stats.items():
                if k.endswith("_raw"):
                    log_dict[f"{k.replace('_raw', '_dist')}"] = wandb.Histogram(v)
                else:
                    log_dict[f"{k}"] = v

            wandb.log(log_dict)

            logging.info(f"epoch: {epoch + 1}, train_iou: {train_iou:.4f}, val_iou: {val_iou:.4f}, train_loss: {train_loss:.4f}, val_loss: {val_loss:.4f}, lr: {optimizer.param_groups[0]['lr']:.6g}")

            # 每10个epoch保存一次可视化结果
            if (epoch + 1) % 10 == 0:
                figure = create_sample_images(model, vis_loader, device, epoch + 1, num_samples=15)
                if figure:
                    wandb.log({"Prediction_Summary": wandb.Image(figure)})
                    plt.close(figure)

            if val_iou > best_iou:
                best_iou = val_iou
                best_epoch = epoch + 1
                save_checkpoint(model, optimizer, epoch, best_iou, best_model_path)
                logging.info(f"New best model saved at epoch {best_epoch} with IoU: {best_iou:.4f}")
                best_precision, best_recall, best_f1 = val_precision, val_recall, val_f1
                if val_iou > 0.8 and val_iou - report_iou > 0.01:
                    report_iou = val_iou
                    elapsed = (datetime.now() - start_time).total_seconds()
                    eta_seconds = (elapsed / (epoch + 1)) * (config["num_epochs"] - (epoch + 1))
                    eta_time = datetime.now() + timedelta(seconds=eta_seconds)
                    send_message(
                        title=f"{experiment_name}：模型最佳指标更新",
                        content=(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M')}\nEpoch: {best_epoch}\nVal IoU: {report_iou:.4f}\nCur lr: {optimizer.param_groups[0]['lr']:.6g}\n预计结束时间: {eta_time.strftime('%Y-%m-%d %H:%M')}"),
                    )
            # if (epoch + 1) % 20 == 0 and epoch > 100:
            #     checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch + 1}.pth")
            #     save_checkpoint(model, optimizer, epoch, best_iou, checkpoint_path)

        wandb.summary["best_epoch"] = best_epoch
        wandb.summary["best_iou"] = best_iou
        wandb.summary["best_precision"] = best_precision
        wandb.summary["best_recall"] = best_recall
        wandb.summary["best_f1"] = best_f1

        if os.path.exists(best_model_path):
            checkpoint = torch.load(best_model_path, map_location=device)
            model.load_state_dict(checkpoint["model_state_dict"])

            # 清理训练过程中的临时检查点
            logging.info("训练成功，开始清理临时检查点...")
            for filename in os.listdir(checkpoint_dir):
                if filename.startswith("checkpoint_epoch_") and filename.endswith(".pth"):
                    file_to_delete = os.path.join(checkpoint_dir, filename)
                    try:
                        os.remove(file_to_delete)
                        logging.info(f"已删除临时检查点: {file_to_delete}")
                    except OSError as e:
                        logging.error(f"删除文件 {file_to_delete} 时出错: {e}")

        _, test_iou, test_precision, test_recall, test_f1 = validate(model, test_loader, loss_fc, device, epoch + 1)
        wandb.log(
            {
                "Result Board/IoU": test_iou,
                "Result Board/F1": test_f1,
                "Result Board/Precision": test_precision,
                "Result Board/Recall": test_recall,
            }
        )
        logging.info(f"Test results - IoU: {test_iou:.4f}, F1: {test_f1:.4f}")

        send_message(
            title=f"实验结束: {experiment_name}",
            content=f"训练完成!\n最佳 Val IoU: {best_iou:.4f} (at epoch {best_epoch})\n测试集 IoU: {test_iou:.4f}",
        )

    except Exception as exc:
        logging.error(f"An error occurred: {exc}", exc_info=True)
        send_message(
            title=f"实验失败: {experiment_name}",
            content=f"实验运行时发生错误: \n{exc}",
        )
        raise

    finally:
        wandb.finish()


if __name__ == "__main__":
    main()