import os 
import time
import torch
import numpy as np

import torch.nn.functional as F
from torch_geometric.data import Batch as PyGBatch
from torch_geometric.data import Data as PyGData

from utils.cometml_logger import visualize_feat_space, plot_cosine_similarity
from models.distill_utils.extended_distillation import ExtendedDistiller

def train_model(
    args,
    model,
    experiment,
    optimizer,
    scheduler,
    criterion,
    train_dataloader,
    epoch,
    train_metrics=None,
    return_preds=False,
):
    model.train()
    ext = isinstance(model, ExtendedDistiller)
    
    y_pred = []
    y_true = []
    
    running_loss, running_ce, running_kd, running_feat = 0, 0, 0, 0
    running_samples = 0
    running_t_feat, running_s_feat, running_labels = [], [], []
    if train_metrics is None:
        running_correct = 0

    for data in train_dataloader:
        meshes, images, labels = prepare_batch(args, data)
        imgs, depth, c_mask = images
        
        kw = {}
        if ext:
            kw["epoch"] = epoch
            kw.update(canopy=c_mask, depth=depth)

        optimizer.zero_grad()
        
        loss, loss_ce, loss_kd, loss_feat, s_logits, t_feat, s_feat = model(
            *meshes, imgs, labels, **kw
        )

        loss.backward()
        optimizer.step()

        preds = s_logits.argmax(dim=1)
        running_loss += loss * labels.size(0)
        running_ce += loss_ce * labels.size(0)
        running_kd += loss_kd * labels.size(0)
        running_feat += loss_feat * labels.size(0)
        running_samples += labels.size(0)
        
        if epoch % args.print_freq == 0:
            running_t_feat.append(t_feat)
            running_s_feat.append(s_feat)
            running_labels.append(labels)
            
        # Update metrics
        if train_metrics is not None:
            train_metrics.update(s_logits.detach(), labels)
        else:
            running_correct += (preds == labels).sum().item()

        # Store Predictions
        y_true.append(labels)
        y_pred.append(preds)    
    
    y_true = torch.cat(y_true).detach()
    y_pred = torch.cat(y_pred).detach() 
    
    # Train outputs
    epoch_loss = (running_loss / running_samples).item() 
    epoch_ce = (running_ce / running_samples).item()
    epoch_kd = (running_kd / running_samples).item()
    epoch_feat = (running_feat / running_samples).item()
    
    epoch_loss = [epoch_loss, epoch_ce, epoch_kd, epoch_feat]
    
    if epoch % args.print_freq == 0:
        t_feat = torch.cat(running_t_feat).detach()
        s_feat = torch.cat(running_s_feat).detach() 
        labels = torch.cat(running_labels).detach() 
        
        plot_cosine_similarity(args, experiment, t_feat, s_feat, epoch, mode="train")
        visualize_feat_space(args, experiment, t_feat, s_feat, labels, epoch, mode="train")
    
    # compute metrics at the end of this epoch
    if train_metrics is not None:
        metrics_dict = train_metrics.compute()
        epoch_acc = metrics_dict["Accuracy"].item()
    else:
        epoch_acc = (running_correct / running_samples).item()
    if return_preds:
        return epoch_loss, epoch_acc, y_true, y_pred
    else:
        return epoch_loss, epoch_acc

def test_model(
    args,
    model,
    optimizer,
    scheduler,
    criterion,
    test_dataloader,
    epoch,
    test_metrics=None,
    return_preds=False,
    mode="val",
):
    model.eval()
    
    y_pred = []
    y_true = []

    features = []
    
    running_loss = 0
    running_samples = 0
    if test_metrics is None:
        running_correct = 0
            
    with torch.no_grad():
        
        for data in test_dataloader:
            _, images, labels = prepare_batch(args, data)
            imgs, _, _ = images
            
            s_feats, s_logits = model.student(imgs, return_features=True)
            
            loss = criterion(s_logits, labels)
            
            preds = s_logits.argmax(dim=1)
            running_loss += loss * labels.size(0)
            running_samples += labels.size(0)
            
            # Update metrics
            if test_metrics is not None:
                test_metrics.update(s_logits.detach(), labels)
            else:
                running_correct += (preds == labels).sum().item()

            # Store Predictions
            y_true.append(labels)
            y_pred.append(preds)    
            
            features.append(s_feats)    
    
    y_true = torch.cat(y_true).detach()
    y_pred = torch.cat(y_pred).detach() 
    
    features = torch.cat(features).detach() 
    
    # Test outputs
    epoch_loss = (running_loss / running_samples).item()
    
    # compute metrics at the end of this epoch
    if test_metrics is not None:
        metrics_dict = test_metrics.compute()
        epoch_acc = metrics_dict["Accuracy"].item()
    else:
        epoch_acc = (running_correct / running_samples).item()
        
    if return_preds and mode=="val":
        return epoch_loss, epoch_acc, y_true, y_pred
    elif return_preds and mode=="predict":
        return epoch_loss, epoch_acc, y_true, y_pred, features
    else:
        return epoch_loss, epoch_acc


def pred_model(
    args,
    model,
    optimizer,
    scheduler,
    criterion,
    pred_dataloader,
    epoch,
    pred_metrics=None,
    return_preds=False,
    mode="val",
):
    model.eval()
    
    y_pred = []
    y_true = []

    features = []
    
    running_loss = 0
    running_samples = 0
    if pred_metrics is None:
        running_correct = 0
    
    with torch.no_grad():
        
        for batch, data in enumerate(pred_dataloader):
            images, labels = data
            images = images.to(args.device, non_blocking=True)
            labels = labels.to(args.device, non_blocking=True)
                        
            s_feats, s_logits = model.student(images, return_features=True)
            
            loss = criterion(s_logits, labels)

            preds = s_logits.argmax(dim=1)
            running_loss += loss * labels.size(0)
            running_samples += labels.size(0)
            
            # Update metrics
            if pred_metrics is not None:
                pred_metrics.update(s_logits.detach(), labels)
            else:
                running_correct += (preds == labels).sum().item()

            # Store Predictions
            y_true.append(labels)
            y_pred.append(preds)    
    
            features.append(s_feats)    
    
    y_true = torch.cat(y_true).detach()
    y_pred = torch.cat(y_pred).detach() 
    
    features = torch.cat(features).detach() 
    
    # Test outputs
    epoch_loss = (running_loss / running_samples).item()
    
    # compute metrics at the end of this epoch
    if pred_metrics is not None:
        metrics_dict = pred_metrics.compute()
        epoch_acc = metrics_dict["Accuracy"].item()
    else:
        epoch_acc = (running_correct / running_samples).item()
        
    if return_preds and mode=="val":
        return epoch_loss, epoch_acc, y_true, y_pred
    elif return_preds and mode=="predict":
        return epoch_loss, epoch_acc, y_true, y_pred, features
    else:
        return epoch_loss, epoch_acc


def prepare_batch(args, data):
    """Return (model_inputs_tuple, images, labels) on args.device for any dataset type."""
    label_dtype = torch.float if args.task == "regression" else torch.long

    # Graphs (MDC_GCN): PyG Batch object
    if isinstance(data, (PyGBatch, PyGData)):
        data = data.to(args.device, non_blocking=True)
        images = privileged_info(args, data.img)
        return (data,), images, data.y
    
    instances, images, labels = data[0], data[1], data[2]
    images = privileged_info(args, images)
    
    if args.num_tasks == 1:
        labels = labels[0].to(args.device, non_blocking=True, dtype=label_dtype)
    else:
        labels = [
            labels[t].to(args.device, non_blocking=True, dtype=label_dtype)
            for t in range(args.num_tasks)
        ]
    
    
    # Meshes (MeshNet++, DGNet): list of dicts -> one batched dict
    if args.dataset_name == "meshes":
        instances = [{k: v for k, v in m.items() if k != "vert_feats"} for m in instances]
        max_verts = max(m["verts"].shape[0] for m in instances)

        batched = {}
        for k in instances[0].keys():
            if k == "verts":
                padded = torch.zeros(len(instances), max_verts, 3)
                for i, m in enumerate(instances):
                    padded[i, :m["verts"].shape[0]] = m["verts"]
                batched[k] = padded.to(args.device, non_blocking=True)
            else:
                batched[k] = torch.stack([m[k] for m in instances]).to(args.device, non_blocking=True)
        return (batched,), images, labels
    
    # Point clouds (PointNet++, DGCNN): dense [B, C, N] tensor or Images
    instances = instances.to(args.device, non_blocking=True, dtype=torch.float)
    return (instances,), images, labels

def privileged_info(args, images):
    """Return (images, depth, canopy_mask) on args.device."""
    
    canopy = depth = None
    if isinstance(images[0], tuple):                       # dataset built with priv=True
        canopy = torch.stack([im[1] for im in images]).to(args.device).float()      # (B,1,H,W)
        images = torch.stack([im[0] for im in images]).to(args.device, non_blocking=True)
        if images.shape[1] == 4:                           # depth rode as channel 4
            depth = images[:, 3:4].clone().masked_fill_(images[:, 3:4] >= 1.0, 0.0)
            images = images[:, :3].contiguous()
    else:
        images = images.to(args.device, non_blocking=True)
    return (images, depth, canopy)