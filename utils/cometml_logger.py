import comet_ml
from comet_ml import Experiment
from comet_ml.integration.pytorch import log_model

import os
import cv2
import torch
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
import torch.nn.functional as F
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
import datetime
from collections import Counter

import matplotlib
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
import seaborn as sns
from PIL import Image, ImageFilter

from pytorch_grad_cam import GradCAM, AblationCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from sklearn.metrics import confusion_matrix

from thop import profile, clever_format

from utils.metrics import initialize_metrics, log_metrics

import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.manifold")

# Initialize CometML Experiment
def create_experiment(args):
    now = datetime.datetime.now()
    
    if isinstance(args.task, list):
        task = "_multi"
    elif args.model_name == "xmodal": # TODO: make this the task and make the XModal model dynamic
        task = ""
    elif args.task == "classification":
        task = "_clf"
    elif args.task == "segmentation":
        task = "_seg"
    elif args.task == "regression":
        task = "_reg"
    else:
        raise ValueError(f"Unrecognized args.task '{args.task}' and args.task is not a list.")
    
    experiment_name = f"{args.model_name}{task}_{args.dataset_name}_{now.strftime('%y%m%d%H%M')}"

    experiment = Experiment(
        api_key="6XqmAhuJUkx6wPhz0sdCRXwRz",
        project_name=args.cometml_project, 
        workspace="gmvincent",
        auto_param_logging=True,
        auto_metric_logging=True,
        log_env_details=True,
    )

    experiment.set_name(experiment_name)
    
    return experiment

def log_experiment(
    args, experiment, metrics, loss, epoch, y_true, y_pred, dataloader, model, mode="train",
):

    # Ensure only rank 0 logs to CometML
    if args.ddp and dist.get_rank() != 0:
        return  
    
    log_metrics(args, experiment, metrics, loss, epoch, mode)
    
    # log plots
    if (epoch >= args.epochs - 1) or (epoch % args.print_freq == 0):
        
        if args.model_name not in ["svm", "rf", "spiral_net", "mdc_gcn", "custom_net", "point_net", "mesh_net", "dgnet", "dgcnn"]:
            plot_cam(args, experiment, model, dataloader, step=epoch, mode=mode)
        
        if args.task == "regression":
            pred_v_actual(args, experiment, y_true, y_pred, epoch, mode)
            plot_residual_histogram(args, experiment, y_true, y_pred, epoch, mode)
        else:
            plot_confusion_matrix(args, experiment, y_true, y_pred, epoch, mode)
            
    if (epoch >= args.epochs - 1) and (mode == "test"):
        # Log Experiment Specific Args
        for arg, value in vars(args).items():
            experiment.log_parameter(arg, value)

        if args.dataset_name in ["meshes", "graph_meshes", "pointclouds", "spirals", "xmodal_features", "tomatotask2d_rgb", "tomatotask2d_rgbd"]:
            plot_dai_results(args, experiment, dataloader, y_pred, y_true, step=epoch, mode=mode)
            
    if mode == "pred":
        cam_model = model.module if hasattr(model, "module") else model
        plot_predictions(args, experiment, cam_model, dataloader, step=epoch, mode=mode)
        plot_cam(args, experiment, cam_model, dataloader, step=epoch, mode=mode)
        
def log_distill_metrics(args, experiment, loss, loss_ce, loss_kd, loss_feat, step, mode="train"):  

    experiment.log_metric(f"{mode}/loss", loss, step=step)
    experiment.log_metric(f"{mode}/loss_ce", loss_ce, step=step)
    experiment.log_metric(f"{mode}/loss_kd", loss_kd, step=step)
    experiment.log_metric(f"{mode}/loss_feat", loss_feat, step=step)
    
def log_model_weights(args, experiment, model):
    # Log model weights
    if args.ddp:
        model = model.module
    log_model(experiment, model, "final_model")
    
    # Calculate and log the number of parameters
    total_params = sum(p.numel() for p in model.parameters())
    experiment.log_parameter("num_parameters", total_params)
    
    # Calculate and log the model size (in MB)
    param_size = sum(p.element_size() * p.numel() for p in model.parameters())
    model_size_mb = param_size / (1024 ** 2)
    experiment.log_parameter("model_size_MB", model_size_mb)
    
    # Calculate and log the number of FLOPs
    #flops, params = profile(model, inputs=(torch.zeros(1, args.input_channels, 64, 64)), verbose=False)
    #flops, params = clever_format([flops, params], "%.3f")

    #experiment.log_parameter("num_flops", flops)

def plot_distribution(args, experiment, dataloader, mode):
    ds = dataloader.dataset
    indices = ds.indices if isinstance(ds, torch.utils.data.Subset) else range(len(ds))
    base = ds.dataset if isinstance(ds, torch.utils.data.Subset) else ds

    if args.num_tasks == 1:
        if args.task == "classification":
            idx = 0
        elif args.task == "regression":
            idx = 1
    counts = Counter(
        (label[idx] if isinstance(label, tuple) else label)
        for i in indices
        for label in [base.get_label(i)]
    )
    freqs = [counts.get(i, 0) for i in range(len(args.classes))]
    
    fig, ax = plt.subplots(figsize=(14, 11))

    # Bar plot with class names as x-axis ticks
    ax.bar(range(len(args.classes)), freqs, color="orchid")
    ax.set_xticks(range(len(args.classes)))
    ax.set_xticklabels(args.classes, rotation=0, ha="center")
    ax.set_xlabel('')
    ax.set_ylabel('Frequency')
    
    # Log the plot to CometML
    experiment.log_figure(figure_name=f"{mode}/data_distribution", figure=fig)
    plt.close(fig)
    

def plot_confusion_matrix(args, experiment, y_true, y_pred, step, mode):
    y_true = y_true.cpu().numpy()
    y_pred = y_pred.cpu().numpy()
    
    cm = confusion_matrix(y_true, y_pred, normalize="true", labels=range(args.num_classes))
    
    fig, ax = plt.subplots(figsize=(20, 18))
    sns.heatmap(
                cm, 
                annot=True, 
                fmt=".2f", 
                cmap="Blues", 
                square=True, 
                cbar=False,
                xticklabels=["Control", "Bacterial Spot", "Septoria Leaf Spot", "Early Blight"],#args.classes,
                yticklabels=["Control", "Bacterial Spot", "Septoria Leaf Spot", "Early Blight"],#args.classes,
                ax=ax,
                annot_kws={"size": 18},
                )
    plt.xlabel("Predicted Labels", fontsize=18)
    plt.ylabel("True Labels", fontsize=18)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    
    # Log the plot to CometML
    experiment.log_figure(figure_name=f"{mode}/cm", figure=plt.gcf(), step=step)
    plt.close(fig)
    

def plot_cam(args, experiment, model, dataloader, step, mode, num_images=4):
    if args.model_name == "xmodal":
        model = model.student
    elif args.ddp:
        model = model.module
    
    target_layer = get_target_layer(args, args.model_name, model)
    cam = GradCAM(model=model, target_layers=target_layer)
    
    data_iter = iter(dataloader)
    if args.dataset_name == "xmodal_features":
        from utils.train_cmkd_utils import prepare_batch
        _, images, labels = prepare_batch(args, next(data_iter))
        inputs, depth, c_mask = images
    else:
        inputs, labels = next(data_iter)
    
    N = min(num_images, labels.shape[0])
    fig, axes = plt.subplots(N, 2, figsize=(8, 4 * N))

    indices = np.random.choice(inputs.shape[0], size=N, replace=False)
    indices = torch.tensor(indices, dtype=torch.long)

    inputs = inputs[indices].to(args.device).float()
    labels = labels[indices].to(args.device).long()
    
    targets = [ClassifierOutputTarget(label.item()) for label in labels]
    grayscale_cam = cam(input_tensor=inputs, targets=targets)
    
    if N == 1:
        axes = [axes]  # make sure it's iterable

    for i in range(N):
        if inputs.shape[1] > 3:
            inputs = inputs[:, :3, :, :]
        
        rgb_img = inputs[i].cpu().permute(1, 2, 0).numpy()
        rgb_img = (rgb_img - rgb_img.min()) / (rgb_img.max() - rgb_img.min() + 1e-8)  # normalize
        visualization = show_cam_on_image(rgb_img, grayscale_cam[i], use_rgb=True)

        axes[i][0].imshow(rgb_img)
        axes[i][0].spines['top'].set_visible(False)
        axes[i][0].spines['right'].set_visible(False)
        axes[i][0].spines['bottom'].set_visible(False)
        axes[i][0].spines['left'].set_visible(False)
        axes[i][0].set_xticks([])
        axes[i][0].set_yticks([])
        
        label_idx = int(labels[i].item())
        label_text = args.classes[label_idx] if isinstance(args.classes[0], str) else str(label_idx)
        axes[i][0].set_ylabel(label_text, fontsize=14, rotation=90, labelpad=40, va='center')
        
        axes[i][1].imshow(visualization)
        axes[i][1].axis("off")
        
        if i == 0:
            axes[i][0].set_title("Input Image")
            axes[i][1].set_title("CAM")
            
    plt.tight_layout()
    experiment.log_figure(figure_name=f"{mode}/cam", figure=fig, step=step)
    plt.close(fig)

def get_target_layer(args, model_name, model):
    model_name = model_name.lower()

    model_targets = {
        "fasterrcnn": lambda m: m.backbone,
        "resnet":     lambda m: m.layer4[-1],
        "vgg":        lambda m: m.features[-1],
        "dense":      lambda m: m.features[-1],
        "mobile":     lambda m: m.features[-1],
        "mnasnet":    lambda m: m.layers[-1],
        "vit":        lambda m: m.encoder.ln if hasattr(m, "encoder") else m.encoder.layers[-1].ln_1,
        "swin":       lambda m: m.features[-1][0].norm1 if hasattr(m, "features") else m.norm,
        "efficient":  lambda m: m.features[-1][0],
        "xmodal":     lambda m: m.backbone.features[-1][0],  
    }

    for key, target_fn in model_targets.items():
        if key in model_name:
            args.target_layer = [target_fn(model)]
            return args.target_layer

    raise ValueError(f"No matching target layer found for model: {model_name}")

def plot_predictions(args, experiment, model, dataloader, step, mode, num_images=4):
    if args.model_name == "xmodal":
        pred_model = model.student.eval()
    else:
        pred_model = model.eval()
        
    for class_idx, class_name in enumerate(args.classes):           
        inputs, labels = next(iter(dataloader))
        
        class_mask = (labels == class_idx).nonzero(as_tuple=True)[0]
        N = min(num_images, len(class_mask))
        if N == 0:
            print(f"No samples of class {class_name} in the current batch.")
            continue
        
        fig, axes = plt.subplots(N, 1, figsize=(4, 4 * N))
        if N == 1:
            axes = [axes]

        # randomly sample num_images from this class
        chosen = np.random.choice(class_mask.cpu(), size=N, replace=False)

        # slice inputs + labels
        imgs = inputs[chosen].to(args.device).float()
        labs = labels[chosen].to(args.device).long()
        if imgs.shape[1] > 3:
            imgs = imgs[:, :3]
            
        with torch.no_grad():
            outputs = pred_model(imgs)
            preds = outputs.argmax(dim=1)
        
        for j in range(N):           
            rgb_img = imgs[j].cpu().permute(1, 2, 0).numpy()
            rgb_img = (rgb_img - rgb_img.min()) / (rgb_img.max() - rgb_img.min() + 1e-8)  # normalize

            ax = axes[j]
            ax.imshow(rgb_img)
            ax.set_xticks([])
            ax.set_yticks([])

            for side in ["top", "bottom", "left", "right"]:
                ax.spines[side].set_visible(False)
                
            pred_label = args.classes[preds[j].item()] 
            ax.set_ylabel(pred_label, fontsize=14, rotation=90, labelpad=40, va='center')

        plt.tight_layout()
        experiment.log_figure(figure_name=f"{mode}/{class_name}_preds", figure=fig, step=step)
        plt.close(fig)


def plot_dai_results(args, experiment, dataloader, y_pred, y_true, step, mode):
    ds, s = dataloader.dataset, dataloader.sampler

    # Reconstruct distributed sampler order
    if isinstance(s, DistributedSampler):
        order = []

        for r in range(s.num_replicas):
            sampler = DistributedSampler(
                ds,
                num_replicas=s.num_replicas,
                rank=r,
                shuffle=s.shuffle,
                seed=s.seed,
                drop_last=s.drop_last
            )
            sampler.set_epoch(s.epoch)
            order.extend(list(sampler))
    else:
        order = list(range(len(ds)))

    # Handle Subset datasets
    base, idx = ((ds.dataset, ds.indices) if isinstance(ds, torch.utils.data.Subset) else (ds, range(len(ds))))

    # Extract DAI and labels
    labels = [base.get_label(idx[i]) for i in order]
    
    if args.dataset_name == "xmodal_features": # and args.tasks == 1
        j = {"classification": 0, "regression": 1}[args.task]
        labels = [label[j] for label in labels]

    df = pd.DataFrame({"dai": [base.get_dai(idx[i]) for i in order], "label": labels})
    y_true = np.asarray(y_true.cpu()).ravel()
    y_pred = np.asarray(y_pred.cpu()).ravel()
        
    if len(df) != len(y_true):
        print(f"WARNING: Length mismatch: dataframe={len(df)}, y_true={len(y_true)}")
        return

    if not np.array_equal(df.label.values, y_true):
        print("WARNING: Prediction order does not match dataset order")
        expected = df.label.values
        print("\n--- DAI ORDER DEBUG ---")
        print("DDP:", args.ddp)
        print("Sampler:", type(s).__name__)
        print("Dataset length:", len(ds))
        print("Expected length:", len(expected))
        print("Actual length:", len(y_true))
        print("Expected labels:", expected[:30])
        print("Actual labels:  ", y_true[:30])
        print("Matching:", np.sum(expected == y_true), "/", len(y_true))
        print("-----------------------\n")
        return
    
    df["correct"] = (y_pred == y_true).astype(float)
    df["treatment"] = df.label.map(dict(enumerate(args.classes)))
    
    # Plot configurations
    plots = [
        ("dai_accuracy", None, "Accuracy", 0.1),
        ("dai_recall", "treatment", "Recall (per treatment)", 0.05)
    ]
    
    for name, hue, ylabel, capsize in plots:
        fig, ax = plt.subplots(figsize=(8, 7))

        sns.pointplot(
            ax=ax, data=df, x="dai", y="correct",
            hue=hue, dodge=0.3 if hue else False,
            color="black" if hue is None else None,
            errorbar=("ci", 95), capsize=capsize
        )
        if hue is None:
            ax.axhline(1 / len(args.classes), ls="--", color="gray")
        
        ax.set_xlabel("Days after inoculation")
        ax.set_ylabel(ylabel)
        ax.set_ylim([0, 1.05])
        
        plt.tight_layout()
        experiment.log_figure(figure_name=f"{mode}/{name}", figure=fig, step=step)
        plt.close(fig)

def plot_cosine_similarity(args, experiment, t_feat, s_feat, step, mode):
    t_feat = F.normalize(t_feat, dim=1)
    s_feat = F.normalize(s_feat, dim=1)

    cos_sim = (t_feat * s_feat).sum(dim=1).detach().cpu()

    fig, ax = plt.subplots(figsize=(8,7))
    
    ax.hist(cos_sim.numpy(), bins=50)
    ax.set_title("Teacher-Student Cosine Similarity")
    ax.set_xlabel("Cosine Similarity")
    ax.set_ylabel("Frequency")
    
    plt.tight_layout()
    experiment.log_figure(figure_name=f"{mode}/feature_similarity", figure=fig, step=step)
    plt.close(fig)
    

def visualize_feat_space(args, experiment, t_feat, s_feat, labels, step, mode):
    t_feat = t_feat.detach().cpu()
    s_feat = s_feat.detach().cpu()
    labels = labels.detach().cpu()
    
    # Combine
    X = torch.cat([t_feat, s_feat], dim=0)
    y = torch.cat([labels, labels], dim=0)

    # Domain labels (teacher vs student)
    domain = torch.cat([
        torch.zeros(len(t_feat)),  # teacher
        torch.ones(len(s_feat))    # student
    ])

    X_embedded = TSNE(n_components=2, perplexity=30, random_state=args.random_seed).fit_transform(X)

    fig, ax = plt.subplots(figsize=(8,7))
    unique_classes = torch.unique(y)
    num_classes = len(unique_classes)
    cmap = plt.cm.get_cmap("tab10", num_classes)

    # Normalize for consistency
    norm = mcolors.Normalize(vmin=y.min().item(), vmax=y.max().item())
    
    # Teacher
    scatter_teacher = ax.scatter(
        X_embedded[:len(t_feat), 0],
        X_embedded[:len(t_feat), 1],
        c=y[:len(t_feat)],
        cmap=cmap,
        norm=norm,
        marker='o',
        alpha=0.8
    )

    # Student
    scatter_student = ax.scatter(
        X_embedded[len(t_feat):, 0],
        X_embedded[len(t_feat):, 1],
        c=y[len(t_feat):],
        cmap=cmap,
        norm=norm,
        marker='x',
        alpha=0.8
    )
    
    legend_elements = []

    # Domain (marker-based)
    legend_elements.append(Line2D([0], [0], marker='o', color='w',
                                 label='Teacher',
                                 markerfacecolor='gray', markersize=8))

    legend_elements.append(Line2D([0], [0], marker='x', color='gray',
                                 label='Student',
                                 markersize=8))

    # Class colors
    for c in unique_classes:
        c_int = int(c)
        color = cmap(norm(c_int))
        legend_elements.append(
            Line2D([0], [0], marker='o', color='w',
                   label=f'Class {int(c)}',
                   markerfacecolor=cmap(int(c)),
                   markersize=8)
        )

    ax.legend(handles=legend_elements, loc='best')

    plt.tight_layout()
    experiment.log_figure(figure_name=f"{mode}/feature_space", figure=fig, step=step)
    plt.close(fig)
    
def visualize_domain_space(args, experiment, lab_feat, field_feat, lab_labels, field_labels):
    lab_feat = lab_feat.detach().cpu()
    field_feat = field_feat.detach().cpu()
    
    lab_labels = lab_labels.detach().cpu()
    field_labels = field_labels.detach().cpu()
    
    # Combine
    X = torch.cat([lab_feat, field_feat], dim=0)
    y = torch.cat([lab_labels, field_labels], dim=0)

    # Domain labels (lab vs field)
    domain = torch.cat([
        torch.zeros(len(lab_feat)),  # lab
        torch.ones(len(field_feat))    # field
    ])

    # t-SNE
    X_embedded = TSNE(n_components=2, perplexity=30, random_state=args.random_seed).fit_transform(X)

    fig, ax = plt.subplots(figsize=(8,7))
    
    unique_classes = torch.unique(y)
    num_classes = len(unique_classes)
    cmap = plt.cm.get_cmap("tab10", num_classes)

    # Normalize for consistency
    norm = mcolors.Normalize(vmin=y.min().item(), vmax=y.max().item())
    
    # Teacher
    scatter_teacher = ax.scatter(
        X_embedded[:len(lab_feat), 0],
        X_embedded[:len(lab_feat), 1],
        c=y[:len(lab_feat)],
        cmap=cmap,
        norm=norm,
        marker='o',
        alpha=0.8
    )

    # Student
    scatter_student = ax.scatter(
        X_embedded[len(lab_feat):, 0],
        X_embedded[len(lab_feat):, 1],
        c=y[len(lab_feat):],
        cmap=cmap,
        norm=norm,
        marker='x',
        alpha=0.8
    )
    
    legend_elements = []

    # Domain (marker-based)
    legend_elements.append(Line2D([0], [0], marker='o', color='w',
                                 label='Lab Domain',
                                 markerfacecolor='gray', markersize=8))

    legend_elements.append(Line2D([0], [0], marker='x', color='gray',
                                 label='Field Domain',
                                 markersize=8))

    # Class colors
    for c in unique_classes:
        c_int = int(c)
        color = cmap(norm(c_int))

        legend_elements.append(
            Line2D([0], [0], marker='o', color='w',
                   label=f'Class {c_int}',
                   markerfacecolor=color,
                   markersize=8)
        )

    ax.legend(handles=legend_elements, loc='best')

    plt.tight_layout()
    experiment.log_figure(figure_name=f"domain_space", figure=fig)
    plt.close(fig)
    
# prediction vs true plots
def pred_v_actual(args, experiment, y_true, y_pred, step, mode):
    true_t = y_true.detach().cpu()
    pred_t = y_pred.detach().cpu()
    
    coefficients = np.polyfit(true_t, pred_t, 1)
    line = np.poly1d(coefficients)

    fig, ax = plt.subplots()
    
    ax.scatter(true_t, pred_t, label="Predictions", color="blue")
    ax.plot(true_t, line(true_t), "r--")
    ax.plot(
        [min(args.classes), max(args.classes)], [min(args.classes), max(args.classes)],
        color="gray", linestyle=":", label="Ideal Fit"
        )

    ax.set_xlabel("True Values")
    ax.set_ylabel("Predicted Values")
    
    ax.set_xlim([min(args.classes), max(args.classes)])
    ax.set_ylim([min(args.classes), max(args.classes)])
    
    plt.legend()
    plt.grid(True)
    
    # Log the plot to CometML
    experiment.log_figure(figure_name=f"{mode}/pred_vs_true", figure=plt.gcf(), step=step)
    plt.close(fig)
    

def plot_residual_histogram(args, experiment, y_true, y_pred, step, mode):

    true_t = y_true.detach().cpu()
    pred_t = y_pred.detach().cpu()

    residuals = true_t - pred_t
    
    fig, _ = plt.subplots()
    plt.hist(residuals, bins=30, edgecolor="k", alpha=0.7, color="blue")
    plt.xlabel("Residuals")
    plt.ylabel("Frequency")
    plt.title("Residuals Distribution")

    # Log the plot to CometML
    experiment.log_figure(figure_name=f"{mode}/residual_histogram", figure=plt.gcf(), step=step)
    plt.close(fig)
