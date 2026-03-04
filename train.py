from utils import *
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"  # Disable oneDNN optimizations for TF warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # Suppress TensorFlow info logs

from model import ImageModel, TextModel, MultiModalGarbageClassifierModel
import logging
logging.basicConfig(level=logging.INFO)


def get_args():
    """Parse command-line arguments for training."""
    parser = argparse.ArgumentParser(description="Train Multi-Modal Garbage Classifier")

    # Paths
    parser.add_argument("--traindata_dir", type=str, required=True, default="garbage_data/CVPR_2024_dataset_Train")
    parser.add_argument("--valdata_dir", type=str, required=True, default="garbage_data/CVPR_2024_dataset_Val")
    parser.add_argument("--save_dir", type=str, default="saved_model", help="Directory to save models")
    parser.add_argument("--transform_train", type=str, default="train")
    parser.add_argument("--transform_val", type=str, default="val")
    parser.add_argument("--transform_test", type=str, default="test")

    # Training params
    parser.add_argument("--epochs", type=int, required=True, default=20)
    parser.add_argument("--batch_size", type=int, required=True, default=16)
    parser.add_argument("--lr", type=float, required=True, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=2e-6)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--tokenizer_name", type=str, required=True, default="distilbert-base-uncased")
    parser.add_argument("--max_len", type=int, default=38)
    parser.add_argument("--stage", type=str, choices=["s1", "s2"], required=True,
                        help="Training stage: s1 (freeze backbones), s2 (fine-tune all)")
    parser.add_argument("--dropout", type=float, default=0.6)

    # Model params
    parser.add_argument("--image_backbone", type=str, required=True, default="resnet18")
    parser.add_argument("--image_feature_dim", type=int, default=512)
    parser.add_argument("--text_feature_dim", type=int, default=512)

    # Device
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = get_args()
    args.save_dir = f"{args.save_dir}_{args.image_backbone}"
    os.makedirs(args.save_dir, exist_ok=True)  # Ensure save directory exists
    args.plots_dir = os.path.join(args.save_dir, f"plots_{args.stage}")
    os.makedirs(args.plots_dir, exist_ok=True)  # Directory for training plots


    device = torch.device(args.device)  # Set device
    print("The code is running on :", device)

    # Build train and validation dataloaders
    train_dataset, train_loader = build_data_loader(
        args.traindata_dir, args.batch_size, args.num_workers, args.transform_train, args.tokenizer_name, args.max_len
    )
    val_dataset, val_loader = build_data_loader(
        args.valdata_dir, args.batch_size, args.num_workers, args.transform_val, args.tokenizer_name, args.max_len
    )
    num_classes = len(train_dataset.class_to_idx)  # Number of classes

    # Stage-based model initialization
    if args.stage == "s1":
        print("Stage 1: Freezing image & text backbones")
        image_model = ImageModel(backbone_name=args.image_backbone, feature_dim=args.image_feature_dim,
                                 dropout_rate=args.dropout, trainable=False).to(device)
        text_model = TextModel(model_name=args.tokenizer_name, feature_dim=args.text_feature_dim,
                               dropout_rate=args.dropout, trainable=False).to(device)

    elif args.stage == "s2":
        print("Stage 2: Fine-tuning all models")
        image_model = ImageModel(backbone_name=args.image_backbone, feature_dim=args.image_feature_dim,
                                 dropout_rate=args.dropout, trainable=True).to(device)
        text_model = TextModel(model_name=args.tokenizer_name, feature_dim=args.text_feature_dim,
                               dropout_rate=args.dropout, trainable=True).to(device)

    # Fusion classifier
    fusion_model = MultiModalGarbageClassifierModel(
        num_classes=num_classes,
        dropout_rate=args.dropout,
        input_image_feature=args.image_feature_dim,
        input_text_feature=args.text_feature_dim
    ).to(device)

    # Optimizer for all trainable parameters
    params = filter(lambda p: p.requires_grad,
                    list(image_model.parameters()) +
                    list(text_model.parameters()) +
                    list(fusion_model.parameters()))
    optimizer = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)

    # Learning rate scheduler
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2, verbose=True)

    # Loss function with label smoothing
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)



    # Lists to track metrics
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    best_val_loss = float('inf')
    ckpt_path = os.path.join(args.save_dir, f"best_model_{args.stage}.pt")

    # Load stage 1 checkpoint if stage 2
    if args.stage == "s2":
        s1_ckpt = os.path.join(args.save_dir, "best_model_s1.pt")
        assert os.path.isfile(s1_ckpt), "Stage 1 checkpoint not found"
        print(f"Loading Stage 1 checkpoint from {s1_ckpt}")
        checkpoint = torch.load(s1_ckpt, map_location=device)
        image_model.load_state_dict(checkpoint["image_model"])
        text_model.load_state_dict(checkpoint["text_model"])
        fusion_model.load_state_dict(checkpoint["fusion_model"])

    early_stopping_counter = 0
    early_stopping_patience = 5

    # ----------------------
    # Training loop
    # ----------------------
    for epoch in range(1, args.epochs + 1):
        epoch_start_time = time.time()

        print(f"\n=== Epoch {epoch}/{args.epochs} ===")

        # Train for one epoch
        train_loss, train_acc = train_one_epoch(
            image_model, text_model, fusion_model, train_loader, optimizer, criterion, device
        )
        print(f"LR after epoch {epoch}: {optimizer.param_groups[0]['lr']:.6f}")

        # Validate
        val_loss, val_acc = validate(
            image_model, text_model, fusion_model, val_loader, criterion, device
        )
        scheduler.step(val_loss)  # Update learning rate

        epoch_duration = time.time() - epoch_start_time

        # Store metrics
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(f"Epoch [{epoch}/{args.epochs}] completed in {epoch_duration/60:.2f} minutes")
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            early_stopping_counter = 0
            torch.save({
                "image_model": image_model.state_dict(),
                "text_model": text_model.state_dict(),
                "fusion_model": fusion_model.state_dict(),
                "args": vars(args),
            }, ckpt_path)
            print(f"Saved best model to {ckpt_path}")

        else:
            early_stopping_counter += 1
            print(f"Early stopping counter: {early_stopping_counter}/{early_stopping_patience}")
            if early_stopping_counter >= early_stopping_patience:
                print("Early stopping triggered!")
                break

        # Plot loss & accuracy curves
        plot_training_curves(train_losses, val_losses, train_accs, val_accs, args.plots_dir)



if __name__ == "__main__":
    main()