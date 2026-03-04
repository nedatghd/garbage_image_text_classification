import os
import time
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from model import ImageModel, TextModel, MultiModalGarbageClassifier
from data_loader import GarbageImageTextDataset
from utils import *
from utils import build_data_loader, plot_roc_auc, plot_confusion_matrix


def get_args():
    parser = argparse.ArgumentParser(description="Test Multi-Modal Garbage Classifier")

    parser.add_argument("--testdata_dir", type=str, default="garbage_data/CVPR_2024_dataset_Test")
    parser.add_argument("--checkpoint", type=str, required=True, default="saved_model/best_model.pt")
    parser.add_argument("--test_result", type=str, default="test_result")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--transform_test", type=str, default="test")
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tokenizer_name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--max_len", type=int, default=38)
    return parser.parse_args()


def main():
    args = get_args()
    device = torch.device(args.device)

    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    saved_args = ckpt["args"]
    image_backbone = saved_args["image_backbone"]

    args.test_result = f"{args.test_result}_{image_backbone}"
    os.makedirs(args.test_result, exist_ok=True)
    results_txt_path = os.path.join(args.test_result, f"evaluation_results_{image_backbone}.txt")


    # Build dataset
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

    # Rebuild models
    image_model = ImageModel(
        backbone_name=saved_args["image_backbone"],
        feature_dim=saved_args["image_feature_dim"],
        dropout_rate=saved_args["dropout"],
        trainable=False
    ).to(device)

    text_model = TextModel(
        model_name=saved_args["tokenizer_name"],
        feature_dim=saved_args["text_feature_dim"],
        dropout_rate=saved_args["dropout"],
        trainable=False
    ).to(device)

    fusion_model = MultiModalGarbageClassifier(
        num_classes=num_classes,
        dropout_rate=saved_args["dropout"],
        input_image_feature=saved_args["image_feature_dim"],
        input_text_feature=saved_args["text_feature_dim"]
    ).to(device)

    # Load weights
    image_model.load_state_dict(ckpt["image_model"])
    text_model.load_state_dict(ckpt["text_model"])
    fusion_model.load_state_dict(ckpt["fusion_model"])

    image_model.eval()
    text_model.eval()
    fusion_model.eval()

    # -------------------------
    # CUDA Accurate Timing
    # -------------------------
    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.time()
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    overall_acc, class_acc, cm, all_labels, all_probs, avg_test_loss  = evaluate(
        image_model,
        text_model,
        fusion_model,
        test_loader,
        device,
        num_classes,
        criterion)

    if device.type == "cuda":
        torch.cuda.synchronize()

    end_time = time.time()

    total_inference_time = end_time - start_time
    num_samples = len(test_dataset)
    num_batches = len(test_loader)
    time_per_sample = total_inference_time / num_samples
    time_per_batch = total_inference_time / num_batches

    # Classification report
    report = classification_report(
        all_labels,
        np.argmax(all_probs, axis=1),
        target_names=class_names
    )

    # Save results
    with open(results_txt_path, "w") as f:
        f.write("=== Evaluation Results ===\n\n")

        f.write(f"Overall Accuracy: {overall_acc:.4f}\n\n")

        f.write("Class-wise Accuracy:\n")
        for i, acc in enumerate(class_acc):
            f.write(f"Class {class_names[i]}: {acc:.4f}\n")

        f.write("\nClassification Report:\n")
        f.write(report)

        f.write("\n\n=== Inference Time (CUDA synchronized) ===\n")
        f.write(f"Total inference time: {total_inference_time:.4f} seconds\n")
        f.write(f"Total samples: {num_samples}\n")
        f.write(f"Total batches: {num_batches}\n")
        f.write(f"Average time per sample: {time_per_sample:.6f} seconds\n")
        f.write(f"Average time per batch: {time_per_batch:.6f} seconds\n")

    # Console output
    print(f"\nOverall Accuracy: {overall_acc:.4f}")

    print("\nClass-wise Accuracy:")
    for i, acc in enumerate(class_acc):
        print(f"Class {class_names[i]}: {acc:.4f}")

    print("\n=== Inference Time (CUDA synchronized) ===")
    print(f"Total inference time: {total_inference_time:.4f} seconds")
    print(f"Average time per sample: {time_per_sample:.6f} seconds")
    print(f"Average time per batch: {time_per_batch:.6f} seconds")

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

    print(f"\nEvaluation results saved to: {results_txt_path}")
    print(f"All evaluation plots saved to: {args.test_result}")


if __name__ == "__main__":
    main()