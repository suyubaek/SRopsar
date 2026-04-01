import torch
from torch.autograd import Variable
import torch.nn.functional as F
from torch import nn

try:
    from itertools import filterfalse as ifilterfalse
except ImportError:
    from itertools import ifilterfalse


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)

        probs_flat = probs.view(-1)
        target_flat = target.view(-1)

        intersection = (probs_flat * target_flat).sum()
        dice_score = (2.0 * intersection + self.smooth) / (probs_flat.sum() + target_flat.sum() + self.smooth)

        return 1.0 - dice_score


class WeightedBCELoss(nn.Module):
    def __init__(self, pos_weight=10.0):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, logits, target):
        pos_weight = torch.tensor(self.pos_weight).to(logits.device)
        bce_loss = F.binary_cross_entropy_with_logits(logits, target.float(), pos_weight=pos_weight)
        return bce_loss


class LovaszLoss(nn.Module):
    def __init__(self, mode="binary", per_image=True, ignore_index=None):
        super().__init__()
        self.mode = mode
        self.per_image = per_image
        self.ignore_index = ignore_index

    def forward(self, logits, target):
        if self.mode == "binary":
            if logits.dim() == 4 and logits.shape[1] == 2:
                logits = logits[:, 1, :, :]

            if logits.dim() == 4 and logits.shape[1] == 1:
                logits = logits.squeeze(1)

            if target.dim() == 4:
                target = target.squeeze(1)

            return self.lovasz_hinge(logits, target, per_image=self.per_image, ignore=self.ignore_index)
        elif self.mode == "multiclass":
            probas = F.softmax(logits, dim=1)

            if target.dim() == 4:
                target = target.squeeze(1)

            return self.lovasz_softmax(probas, target, per_image=self.per_image, ignore=self.ignore_index)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    @staticmethod
    def lovasz_grad(gt_sorted):
        """
        Computes gradient of the Lovasz extension w.r.t sorted errors
        """
        p = len(gt_sorted)
        gts = gt_sorted.sum()
        intersection = gts - gt_sorted.float().cumsum(0)
        union = gts + (1 - gt_sorted).float().cumsum(0)
        jaccard = 1.0 - intersection / union
        if p > 1:  # cover 1-pixel case
            jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
        return jaccard

    @staticmethod
    def lovasz_hinge(logits, labels, per_image=True, ignore=None):
        if per_image:
            loss = LovaszLoss.mean(LovaszLoss.lovasz_hinge_flat(*LovaszLoss.flatten_binary_scores(log.unsqueeze(0), lab.unsqueeze(0), ignore)) for log, lab in zip(logits, labels))
        else:
            loss = LovaszLoss.lovasz_hinge_flat(*LovaszLoss.flatten_binary_scores(logits, labels, ignore))
        return loss

    @staticmethod
    def lovasz_hinge_flat(logits, labels):
        if len(labels) == 0:
            return logits.sum() * 0.0
        signs = 2.0 * labels.float() - 1.0
        errors = 1.0 - logits * Variable(signs)
        errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
        perm = perm.data
        gt_sorted = labels[perm]
        grad = LovaszLoss.lovasz_grad(gt_sorted)
        loss = torch.dot(F.relu(errors_sorted), Variable(grad))
        return loss

    @staticmethod
    def flatten_binary_scores(scores, labels, ignore=None):
        scores = scores.view(-1)
        labels = labels.view(-1)
        if ignore is None:
            return scores, labels
        valid = labels != ignore
        vscores = scores[valid]
        vlabels = labels[valid]
        return vscores, vlabels

    @staticmethod
    def lovasz_softmax(probas, labels, classes="present", per_image=False, ignore=None):
        if per_image:
            loss = LovaszLoss.mean(LovaszLoss.lovasz_softmax_flat(*LovaszLoss.flatten_probas(prob.unsqueeze(0), lab.unsqueeze(0), ignore), classes=classes) for prob, lab in zip(probas, labels))
        else:
            loss = LovaszLoss.lovasz_softmax_flat(*LovaszLoss.flatten_probas(probas, labels, ignore), classes=classes)
        return loss

    @staticmethod
    def lovasz_softmax_flat(probas, labels, classes="present"):
        if probas.numel() == 0:
            return probas * 0.0
        C = probas.size(1)
        losses = []
        class_to_sum = list(range(C)) if classes in ["all", "present"] else classes
        for c in class_to_sum:
            fg = (labels == c).float()  # foreground for class c
            if classes == "present" and fg.sum() == 0:
                continue
            if C == 1:
                if len(classes) > 1:
                    raise ValueError("Sigmoid output possible only with 1 class")
                class_pred = probas[:, 0]
            else:
                class_pred = probas[:, c]
            errors = (Variable(fg) - class_pred).abs()
            errors_sorted, perm = torch.sort(errors, 0, descending=True)
            perm = perm.data
            fg_sorted = fg[perm]
            losses.append(torch.dot(errors_sorted, Variable(LovaszLoss.lovasz_grad(fg_sorted))))
        return LovaszLoss.mean(losses)

    @staticmethod
    def flatten_probas(probas, labels, ignore=None):
        if probas.dim() == 3:
            B, H, W = probas.size()
            probas = probas.view(B, 1, H, W)
        B, C, H, W = probas.size()
        probas = probas.permute(0, 2, 3, 1).contiguous().view(-1, C)
        labels = labels.view(-1)
        if ignore is None:
            return probas, labels
        valid = labels != ignore
        vprobas = probas[valid.nonzero().squeeze()]
        vlabels = labels[valid]
        return vprobas, vlabels

    @staticmethod
    def isnan(x):
        return x != x

    @staticmethod
    def mean(l, ignore_nan=False, empty=0):
        l = iter(l)
        if ignore_nan:
            l = ifilterfalse(LovaszLoss.isnan, l)
        try:
            n = 1
            acc = next(l)
        except StopIteration:
            if empty == "raise":
                raise ValueError("Empty mean")
            return empty
        for n, v in enumerate(l, 2):
            acc += v
        if n == 1:
            return acc
        return acc / n


class LovaszBCELoss(nn.Module):
    def __init__(self, lovasz_weight=0.5, bce_weight=0.5, per_image=True, ignore_index=None):
        super(LovaszBCELoss, self).__init__()
        self.lovasz_weight = lovasz_weight
        self.bce_weight = bce_weight
        self.lovasz = LovaszLoss(mode="binary", per_image=per_image, ignore_index=ignore_index)
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, target):
        loss_lovasz = self.lovasz(logits, target)

        # Prepare for BCE
        # BCE expects logits [B, 1, H, W] for target [B, 1, H, W] or [B, H, W]
        # LovaszBinary handles shape internaly, but BCE needs explicit check usually

        # Ensure logits are [B, 1, H, W] or [B, C, H, W] depending on what Model returns
        # Usually for binary:
        # If [B, 2, H, W], take channel 1.

        logit_for_bce = logits
        if logits.dim() == 4 and logits.shape[1] == 2:
            logit_for_bce = logits[:, 1:2, :, :]  # Keep channel dim for BCE: [B, 1, H, W]

        # If model returns [B, 1, H, W], it's fine.

        # Target for BCE should be float and same shape as logits usually (or broadcastable)
        target_for_bce = target.float()
        if target_for_bce.dim() == 3:
            target_for_bce = target_for_bce.unsqueeze(1)  # [B, 1, H, W]

        loss_bce = self.bce(logit_for_bce, target_for_bce)

        return self.lovasz_weight * loss_lovasz + self.bce_weight * loss_bce


class CombinedLoss(nn.Module):
    def __init__(self, dice_weight: float = 0.5, bce_weight: float = 0.5, lovasz_weight: float = 0.5) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.dice_loss = DiceLoss()

        self.bce_weight = bce_weight
        self.bce_loss = nn.BCEWithLogitsLoss()

        self.lovasz_weight = lovasz_weight
        self.lovasz_loss = LovaszLoss(mode="binary")

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target.float()

        dice_loss = self.dice_loss(logits, target)
        bce_loss = self.bce_loss(logits, target)
        lovasz_loss = self.lovasz_loss(logits, target)

        combined_loss = (self.dice_weight * dice_loss) + (self.bce_weight * bce_loss) + (self.lovasz_weight * lovasz_loss)
        return combined_loss, dice_loss, bce_loss, lovasz_loss
