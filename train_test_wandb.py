from utils import *
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"  # Disable oneDNN optimizations for TF warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # Suppress TensorFlow info logs

from model import ImageModel, TextModel, MultiModalGarbageClassifier, AttentionFusionGarbageClassifier, SimpleWeightedFusionClassifier
from utils import evaluate, plot_confusion_matrix, plot_roc_auc

import logging
logging.basicConfig(level=logging.INFO)

torch.backends.cuda.enable_flash_sdp(False)

def get_args():
    """Parse command-line arguments for training."""
    parser = argparse.ArgumentParser(description="Train Multi-Modal Garbage Classifier")

    # Paths (Train/Test/Val)
    parser.add_argument("--traindata_dir", type=str, default="garbage_data/CVPR_2024_dataset_Train")
    parser.add_argument("--valdata_dir", type=str, default="garbage_data/CVPR_2024_dataset_Val")
    parser.add_argument("--save_dir", type=str, default="saved_model", help="Directory to save models")
    parser.add_argument("--testdata_dir", type=str, default="garbage_data/CVPR_2024_dataset_Test")
    parser.add_argument("--test_result", type=str, default="test_result")

    # Transformation params
    parser.add_argument("--transform_train", type=str, default="train")
    parser.add_argument("--transform_val", type=str, default="val")
    parser.add_argument("--transform_test", type=str, default="test")

    # Training params
    parser.add_argument("--epochs", type=int, required=True, default=20)
    parser.add_argument("--batch_size", type=int, required=True, default=16)
    parser.add_argument("--lr", type=float, required=True, default=2e-4)
    parser.add_argument("--weight_decay", required=True, type=float, default=2e-6)
    parser.add_argument("--label_smoothing", required=True, type=float, default=0.05)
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


    # Start a new wandb run to track this script.
    run = wandb.init(
        # Set the wandb entity where your project will be logged (generally your team name).
        entity="ntghd-calgary-university",
        # Set the wandb project where this run will be logged.
        project="vit_b_16_with_attention_fusion",
        # Track hyperparameters and run metadata.
        config={
            "Number of epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay,
            "tokenizer_name": args.tokenizer_name,
            "image_backbone": args.image_backbone,
            "stage": args.stage
        },
    )

    config = wandb.config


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
        print("Stage 2: Fine-tuning all weights")
        image_model = ImageModel(backbone_name=args.image_backbone, feature_dim=args.image_feature_dim,
                                 dropout_rate=args.dropout, trainable=True).to(device)
        text_model = TextModel(model_name=args.tokenizer_name, feature_dim=args.text_feature_dim,
                               dropout_rate=args.dropout, trainable=True).to(device)

    # Fusion classifier
    # fusion_model = MultiModalGarbageClassifierModel(
    #     num_classes=num_classes,
    #     dropout_rate=args.dropout,
    #     input_image_feature=args.image_feature_dim,
    #     input_text_feature=args.text_feature_dim
    # ).to(device)

    # fusion_model = AttentionFusionGarbageClassifier(
    #     num_classes=num_classes,
    #     dropout_rate=args.dropout,
    #     input_image_feature=args.image_feature_dim,
    #     input_text_feature=args.text_feature_dim
    # ).to(device)


    fusion_model = SimpleWeightedFusionClassifier(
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


    wandb.watch(fusion_model, log="all")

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
        checkpoint = torch.load(s1_ckpt, map_location=device, weights_only=True)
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

        # Log metrics
        wandb.log({
            "epoch": epoch + 1,
            "train_loss": train_losses,
            "val_loss": val_losses,
            "val_accuracy": val_acc
        })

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

    # --- Automatically run test after Stage 2

    if args.stage == "s2":

        print("\n========== Starting Final Test Evaluation ==========")

        # Load best Stage 2 model
        best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)

        image_model.load_state_dict(best_ckpt["image_model"])
        text_model.load_state_dict(best_ckpt["text_model"])
        fusion_model.load_state_dict(best_ckpt["fusion_model"])

        image_model.eval()
        text_model.eval()
        fusion_model.eval()

        # Build test loader
        test_dataset, test_loader = build_data_loader(
            args.testdata_dir,
            args.batch_size,
            args.num_workers,
            args.transform_test,
            args.tokenizer_name,
            args.max_len
        )

        num_classes = len(test_dataset.class_to_idx)
        class_names = list(test_dataset.class_to_idx.keys())

        if device.type == "cuda":
            torch.cuda.synchronize()

        start_time = time.time()

        overall_acc, class_acc, cm, all_labels, all_probs, avg_test_loss = evaluate(
            image_model,
            text_model,
            fusion_model,
            test_loader,
            device,
            num_classes,
            criterion
        )

        if device.type == "cuda":
            torch.cuda.synchronize()

        end_time = time.time()

        total_inference_time = end_time - start_time
        time_per_sample = total_inference_time / len(test_dataset)

        # Classification report
        report = classification_report(
            all_labels,
            np.argmax(all_probs, axis=1),
            target_names=class_names
        )

        # Create test result directory
        args.test_result = f"{args.test_result}_{args.image_backbone}"
        os.makedirs(args.test_result, exist_ok=True)

        results_txt_path = os.path.join(
            args.test_result,
            f"evaluation_results_{args.image_backbone}.txt"
        )

        with open(results_txt_path, "w") as f:
            f.write("=== Final Test Results ===\n\n")
            f.write(f"Overall Accuracy: {overall_acc:.4f}\n\n")

            f.write("Class-wise Accuracy:\n")
            for i, acc in enumerate(class_acc):
                f.write(f"Class {class_names[i]}: {acc:.4f}\n")

            f.write("\nClassification Report:\n")
            f.write(report)

            f.write("\n\nInference Time:\n")
            f.write(f"Total inference time: {total_inference_time:.4f} sec\n")
            f.write(f"Avg time per sample: {time_per_sample:.6f} sec\n")

        # Save plots
        plot_confusion_matrix(
            cm,
            class_names,
            os.path.join(args.test_result, "confusion_matrix.png")
        )

        plot_roc_auc(
            all_labels,
            all_probs,
            num_classes,
            class_names,
            os.path.join(args.test_result, "roc_auc.png")
        )

        # Log final test data and confusion matrix
        wandb.log({
            "test_loss": avg_test_loss,
            "test_accuracy": overall_acc,
            "confusion_matrix": wandb.plot.confusion_matrix(
                y_true=all_labels, 
                preds=np.argmax(all_probs, axis=1),
                class_names=class_names
            )
        })
        print("\n========== Final Test Completed ==========")
        print(f"Overall Test Accuracy: {overall_acc:.4f}")
        print(f"Results saved to: {results_txt_path}")

if __name__ == "__main__":
    main()