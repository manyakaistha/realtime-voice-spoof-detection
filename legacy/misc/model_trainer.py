import os
import math
import numpy as np
import pandas as pd
import soundfile as sf

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.functional as aF
from torch.utils.data import Dataset, DataLoader

from transformers import WavLMModel
from peft import LoraConfig, get_peft_model
from sklearn.metrics import roc_curve

# from kaggle_secrets import UserSecretsClient
# user_secrets = UserSecretsClient()
# WB_KEY = user_secrets.get_secret("SIH_WB_KEY")

import wandb
WANDB_PROJECT = "telephony-deepfake-detector"
WANDB_RUN_NAME = "wavlm-lfcc-fp16-32k-telephoney-v2"

wandb.login(key=WB_KEY)


DATASET_DIR = "/kaggle/input/datasets/<ACCOUNT_SLUG>/telephony-voice-clone-dataset/baked_telephony_dataset"
OUTPUT_CHECKPOINT = "best_telephony_detector.pth"
NUM_EPOCHS = 16
ACTIVE_EPOCHS = list(range(1, 17))
BATCH_SIZE = 32
NUM_WORKERS = 4
USE_AMP = True
EPOCH_FRACTION = 1.0
VAL_FRACTION = 1.0


class LFCCFrontEnd(nn.Module):
    def __init__(self, sample_rate=16000, n_filter=60, n_lfcc=20, f_min=300.0, f_max=4000.0):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_lfcc = n_lfcc

        self.lfcc_transform = torchaudio.transforms.LFCC(
            sample_rate=sample_rate, n_lfcc=n_lfcc, n_filter=n_filter,
            f_min=f_min, f_max=f_max, dct_type=2, norm='ortho', log_lf=True,
            speckwargs={"n_fft": 512, "win_length": 320, "hop_length": 160, "center": True}
        )

        self.downsampler = nn.Sequential(
            nn.Conv1d(in_channels=60, out_channels=64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=64),
            nn.GELU()
        )

    def forward(self, x):
        static = self.lfcc_transform(x)
        delta = aF.compute_deltas(static)
        delta_delta = aF.compute_deltas(delta)
        lfcc_feat = torch.cat([static, delta, delta_delta], dim=1)

        if lfcc_feat.shape[-1] > 400:
            lfcc_feat = lfcc_feat[:, :, :400]
        elif lfcc_feat.shape[-1] < 400:
            lfcc_feat = F.pad(lfcc_feat, (0, 400 - lfcc_feat.shape[-1]))

        aligned_lfcc = self.downsampler(lfcc_feat)
        return aligned_lfcc.transpose(1, 2)


class WavLMFrontEnd(nn.Module):
    def __init__(self, pretrained_model_name="microsoft/wavlm-base-plus", use_lora=True):
        super().__init__()
        self.wavlm = WavLMModel.from_pretrained(pretrained_model_name)

        self.wavlm.freeze_feature_encoder()
        for param in self.wavlm.parameters():
            param.requires_grad = False

        if use_lora:
            lora_config = LoraConfig(
                r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                layers_to_transform=[6, 7, 8, 9, 10, 11], lora_dropout=0.1, bias="none"
            )
            self.wavlm = get_peft_model(self.wavlm, lora_config)

        self.layer_weights = nn.Parameter(torch.ones(13) / 13)
        self.compressor = nn.Sequential(
            nn.Linear(768, 128), nn.LayerNorm(128), nn.GELU()
        )

    def forward(self, x):
        if self.training and not x.requires_grad:
            x = x.requires_grad_(True)

        outputs = self.wavlm(x, output_hidden_states=True)
        hidden_states = outputs.hidden_states

        norm_weights = F.softmax(self.layer_weights, dim=0)
        weighted_representation = sum(state * weight for state, weight in zip(hidden_states, norm_weights))

        if weighted_representation.shape[1] != 200:
            weighted_representation = weighted_representation.transpose(1, 2)
            weighted_representation = F.interpolate(
                weighted_representation, size=200, mode='linear', align_corners=False
            ).transpose(1, 2)

        return self.compressor(weighted_representation)


class CrossAttentionFusion(nn.Module):
    def __init__(self, wavlm_dim=128, lfcc_dim=64, num_heads=8):
        super().__init__()
        self.attn_dim = wavlm_dim
        self.k_proj = nn.Linear(lfcc_dim, self.attn_dim)
        self.v_proj = nn.Linear(lfcc_dim, self.attn_dim)

        self.cross_attn = nn.MultiheadAttention(embed_dim=self.attn_dim, num_heads=num_heads, batch_first=True)
        self.layer_norm_wavlm = nn.LayerNorm(wavlm_dim)
        self.layer_norm_lfcc = nn.LayerNorm(lfcc_dim)

    def forward(self, wavlm_tensor, lfcc_tensor):
        q = self.layer_norm_wavlm(wavlm_tensor)
        k = self.k_proj(self.layer_norm_lfcc(lfcc_tensor))
        v = self.v_proj(self.layer_norm_lfcc(lfcc_tensor))

        attn_out, _ = self.cross_attn(query=q, key=k, value=v)
        enriched_wavlm = wavlm_tensor + attn_out
        return torch.cat([enriched_wavlm, lfcc_tensor], dim=-1)


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.attn_left = nn.Linear(out_dim, 1, bias=False)
        self.attn_right = nn.Linear(out_dim, 1, bias=False)
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, h):
        wh = self.linear(h)
        e_left = self.attn_left(wh)
        e_right = self.attn_right(wh)

        attn_weights = self.leaky_relu(e_left + e_right.transpose(1, 2))
        attn_weights = F.softmax(attn_weights, dim=-1)

        out = torch.bmm(attn_weights, wh)
        return F.elu(out + wh)


class ModifiedAASISTBackend(nn.Module):
    def __init__(self, in_features=192, gat_hidden=128, embedding_dim=160):
        super().__init__()
        self.gat1 = GraphAttentionLayer(in_features, gat_hidden)
        self.gat2 = GraphAttentionLayer(gat_hidden, gat_hidden)
        self.readout = nn.Sequential(
            nn.Linear(gat_hidden * 2, embedding_dim), nn.LayerNorm(embedding_dim), nn.GELU()
        )

    def forward(self, fused_tensor):
        x = self.gat1(fused_tensor)
        x = self.gat2(x)
        max_pool, _ = torch.max(x, dim=1)
        mean_pool = torch.mean(x, dim=1)
        return self.readout(torch.cat([max_pool, mean_pool], dim=-1))


class TelephonyDeepfakeDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.lfcc_branch = LFCCFrontEnd()
        self.wavlm_branch = WavLMFrontEnd()
        self.fusion = CrossAttentionFusion()
        self.aasist_backend = ModifiedAASISTBackend()
        self.classifier = nn.Sequential(
            nn.Linear(160, 64), nn.LayerNorm(64), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(64, 2)
        )

    def forward(self, x):
        with torch.amp.autocast('cuda', enabled=False):
            lfcc_feat = self.lfcc_branch(x.float())

        wavlm_feat = self.wavlm_branch(x)
        fused_feat = self.fusion(wavlm_feat, lfcc_feat)
        graph_emb = self.aasist_backend(fused_feat)
        logits = self.classifier(graph_emb)

        return logits, graph_emb


class OCSoftmaxLoss(nn.Module):
    def __init__(self, feat_dim=160, r_real=0.9, r_fake=0.2, alpha=20.0):
        super().__init__()
        self.r_real, self.r_fake, self.alpha = r_real, r_fake, alpha
        self.center = nn.Parameter(torch.randn(1, feat_dim))
        nn.init.kaiming_uniform_(self.center, a=math.sqrt(5))

    def forward(self, embeddings, labels):
        w = F.normalize(self.center, p=2, dim=1)
        x = F.normalize(embeddings, p=2, dim=1)
        scores = torch.mm(x, w.transpose(0, 1)).squeeze(-1)

        loss = torch.where(
            labels == 0,
            F.softplus(-self.alpha * (scores - self.r_real)),
            F.softplus(self.alpha * (scores - self.r_fake))
        ).mean()
        return loss


class BakedTelephonyDataset(Dataset):
    def __init__(self, manifest_csv, base_dir=None, fraction=1.0):
        super().__init__()
        if not os.path.exists(manifest_csv):
            raise FileNotFoundError(f"Manifest not found: {manifest_csv}")

        full_df = pd.read_csv(manifest_csv)
        manifest_parent = os.path.dirname(os.path.abspath(manifest_csv))

        def _resolve_path(p):
            if os.path.isabs(p): return p
            if base_dir is not None: return os.path.join(base_dir, p)
            if os.path.exists(p): return p
            candidate = os.path.join(manifest_parent, p)
            if os.path.exists(candidate): return candidate
            candidate = os.path.join(os.path.dirname(manifest_parent), p)
            if os.path.exists(candidate): return candidate
            return p

        full_df['path'] = full_df['path'].apply(_resolve_path)

        if fraction >= 1.0:
            self.df = full_df
        else:
            real_df, fake_df = full_df[full_df['label'] == 0], full_df[full_df['label'] == 1]
            n_samples = max(int(min(len(real_df), len(fake_df)) * fraction), 1)
            self.df = pd.concat([
                real_df.sample(min(n_samples, len(real_df)), random_state=42),
                fake_df.sample(min(n_samples, len(fake_df)), random_state=42)
            ]).sample(frac=1.0, random_state=42).reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        file_path, label = row['path'], int(row['label'])
        try:
            data, _ = sf.read(file_path, dtype='float32')
            return torch.from_numpy(data), label
        except Exception as e:
            print(f"Warning: Corrupted file skipped ({file_path}): {e}")
            return torch.zeros(64000, dtype=torch.float32), label


def compute_eer(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores)
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return float("nan"), float("nan")

    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    difference = fpr - fnr

    best_idx = np.argmin(np.abs(difference))
    optimal_threshold = float(thresholds[best_idx])
    crossing = np.where(np.diff(np.sign(difference)) != 0)[0]

    if len(crossing) == 0:
        return float((fpr[best_idx] + fnr[best_idx]) / 2.0), optimal_threshold

    i = crossing[0]
    x1, x2 = difference[i], difference[i + 1]
    y1, y2 = fpr[i], fpr[i + 1]

    if x2 == x1:
        return float((fpr[i] + fnr[i]) / 2.0), optimal_threshold

    eer = y1 + (0.0 - x1) * (y2 - y1) / (x2 - x1)
    return float(np.clip(eer, 0.0, 1.0)), optimal_threshold


def train_epoch(model, dataloader, optimizer, scaler, ce_criterion, oc_criterion, oc_weight, device, epoch, trainable_params):
    model.train()
    running_loss = 0.0

    for batch_idx, (audio, labels) in enumerate(dataloader):
        audio, labels = audio.to(device), labels.to(device)

        optimizer.zero_grad()

        with torch.amp.autocast('cuda', enabled=USE_AMP):
            logits, embeddings = model(audio)
            ce_loss = ce_criterion(logits, labels)
            oc_loss = oc_criterion(embeddings, labels)
            loss = ce_loss + (oc_weight * oc_loss)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()

        wandb.log({
            "train/batch_total_loss": loss.item(),
            "train/batch_ce_loss": ce_loss.item(),
            "train/batch_oc_loss": oc_loss.item(),
            "train/lr_base": optimizer.param_groups[0]['lr'],
            "train/lr_oc_center": optimizer.param_groups[2]['lr'],
            "epoch_progress": epoch + (batch_idx / len(dataloader))
        })

        if batch_idx % 50 == 0:
            print(f"Epoch [{epoch}] Batch [{batch_idx}/{len(dataloader)}] "
                  f"Loss: {loss.item():.4f} (CE: {ce_loss.item():.4f}, OC: {oc_loss.item():.4f})")

    return running_loss / len(dataloader)


def validate_epoch(model, dataloader, ce_criterion, oc_criterion, oc_weight, device):
    model.eval()
    val_loss = 0.0
    all_labels, all_ce_scores, all_oc_scores = [], [], []

    w = F.normalize(oc_criterion.center, p=2, dim=1)

    with torch.no_grad():
        for audio, labels in dataloader:
            audio, labels = audio.to(device), labels.to(device)

            with torch.amp.autocast('cuda', enabled=USE_AMP):
                logits, embeddings = model(audio)
                ce_loss = ce_criterion(logits, labels)
                oc_loss = oc_criterion(embeddings, labels)
                loss = ce_loss + (oc_weight * oc_loss)

            val_loss += loss.item()

            probs = F.softmax(logits, dim=-1)
            ce_scores = probs[:, 1].cpu().numpy()

            x = F.normalize(embeddings, p=2, dim=1)
            oc_scores = -torch.mm(x, w.transpose(0, 1)).squeeze(-1).cpu().numpy()

            all_labels.extend(labels.cpu().numpy())
            all_ce_scores.extend(ce_scores)
            all_oc_scores.extend(oc_scores)

    avg_loss = val_loss / len(dataloader)

    ce_eer, ce_thresh = compute_eer(all_labels, all_ce_scores)
    oc_eer, oc_thresh = compute_eer(all_labels, all_oc_scores)

    return avg_loss, ce_eer, oc_eer, ce_thresh, oc_thresh


def run_training_pipeline(model):
    wandb.init(
        project=WANDB_PROJECT,
        name=WANDB_RUN_NAME,
        config={
            "num_epochs": NUM_EPOCHS,
            "batch_size": BATCH_SIZE,
            "use_amp": USE_AMP,
            "epoch_fraction": EPOCH_FRACTION,
            "architecture": "WavLM(LoRA)+LFCC (Fused) -> CrossAttn -> GAT -> OC-Softmax",
            "lora_r": 8,
            "lora_alpha": 16,
            "cross_attn_heads": 8,
            "gat_hidden": 128,
            "oc_alpha": 20.0
        }
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    ce_criterion = nn.CrossEntropyLoss().to(device)
    oc_criterion = OCSoftmaxLoss(feat_dim=160).to(device)
    oc_weight = 0.5

    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad: continue
        if param.ndim <= 1 or "layer_norm" in name or "bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = torch.optim.AdamW([
        {'params': decay_params, 'weight_decay': 1e-4, 'lr': 1e-4},
        {'params': no_decay_params, 'weight_decay': 0.0, 'lr': 1e-4},
        {'params': oc_criterion.parameters(), 'weight_decay': 0.0, 'lr': 1e-3}
    ])

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    best_eer = float('inf')

    print(f"Starting training on {device}...")

    val_manifest = os.path.join(DATASET_DIR, "static_val_set_manifest.csv")
    val_dataset = BakedTelephonyDataset(val_manifest, fraction=VAL_FRACTION)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    for epoch in range(1, NUM_EPOCHS + 1):
        if epoch not in ACTIVE_EPOCHS: continue

        manifest_file = os.path.join(DATASET_DIR, f"epoch_{epoch:02d}_manifest.csv")
        if not os.path.exists(manifest_file): continue

        epoch_dataset = BakedTelephonyDataset(manifest_file, fraction=EPOCH_FRACTION)
        train_loader = DataLoader(epoch_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)

        print(f"\nEpoch {epoch} | Dataset size: {len(epoch_dataset)}")

        train_loss = train_epoch(model, train_loader, optimizer, scaler, ce_criterion, oc_criterion, oc_weight, device, epoch, trainable_params)
        val_loss, ce_eer, oc_eer, ce_thresh, oc_thresh = validate_epoch(model, val_loader, ce_criterion, oc_criterion, oc_weight, device)
        scheduler.step()

        print(f"\nEpoch {epoch} Summary")
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"Val CE-EER: {ce_eer * 100:.2f}% (Threshold: {ce_thresh:.4f})")
        print(f"Val OC-EER: {oc_eer * 100:.2f}% (Threshold: {oc_thresh:.4f})")

        wandb.log({
            "epoch": epoch,
            "train/epoch_loss": train_loss,
            "val/epoch_loss": val_loss,
            "val/ce_eer": ce_eer,
            "val/oc_eer": oc_eer,
            "val/ce_threshold": ce_thresh,
            "val/oc_threshold": oc_thresh,
            "val/best_ce_eer": min(ce_eer, best_eer)
        })

        if np.isnan(ce_eer):
            print("Warning: CE-EER is NaN (single-class val set), skipping checkpoint save.")
        elif ce_eer < best_eer:
            best_eer = ce_eer
            print(f"New best CE-EER: {best_eer * 100:.2f}%. Saving checkpoint...")

            checkpoint = {
                'epoch': epoch,
                'model_config': {
                    'wavlm_pretrained': "microsoft/wavlm-base-plus",
                    'lora_r': 8, 'lora_alpha': 16, 'lora_target_modules': ["q_proj", "v_proj"],
                    'lora_layers': [6, 7, 8, 9, 10, 11], 'cross_attn_heads': 8,
                    'gat_hidden': 128, 'embedding_dim': 160,
                    'label_map': {0: "bonafide_real", 1: "spoofed_fake"}
                },
                'model_state_dict': {
                    k: v for k, v in model.state_dict().items()
                    if k in dict(model.named_parameters()) and dict(model.named_parameters())[k].requires_grad
                },
                'oc_center': oc_criterion.state_dict(),
                'ce_optimal_threshold': ce_thresh, 'oc_optimal_threshold': oc_thresh,
                'val_ce_eer': ce_eer, 'val_oc_eer': oc_eer, 'oc_weight': oc_weight,
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
            }
            torch.save(checkpoint, OUTPUT_CHECKPOINT)

            artifact = wandb.Artifact(
                name=f"telephony-detector-best",
                type="model",
                description=f"Best Model Checkpoint (Epoch {epoch})",
                metadata={"epoch": epoch, "ce_eer": ce_eer, "oc_eer": oc_eer}
            )
            artifact.add_file(OUTPUT_CHECKPOINT)
            wandb.log_artifact(artifact)

    print("\nTraining complete.")
    wandb.finish()


if __name__ == "__main__":
    print("Initializing TelephonyDeepfakeDetector...")
    model = TelephonyDeepfakeDetector()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Model loaded: {trainable:,} trainable / {total:,} total parameters")

    run_training_pipeline(model)
