from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="智能商品标题分类系统 CLI")
    subparsers = parser.add_subparsers(dest="action", required=True)

    process_parser = subparsers.add_parser("process", help="数据清洗、去重、分层切分与分词")
    process_parser.add_argument(
        "--no-resplit",
        action="store_true",
        help="保留原始划分（仅去重并剔除训练集泄漏；若 valid==test 仍会自动重划）",
    )

    train_parser = subparsers.add_parser("train", help="模型训练与验证")
    train_parser.add_argument(
        "--freeze-bert", action="store_true", help="冻结 BERT 参数，仅训练分类头"
    )
    train_parser.add_argument(
        "--no-resume", action="store_true", help="忽略已有 checkpoint，从头训练"
    )

    eval_parser = subparsers.add_parser("evaluate", help="在测试集/验证集上评估模型")
    eval_parser.add_argument(
        "--split", choices=["valid", "test"], default="test", help="选择评估数据集"
    )

    subparsers.add_parser("predict", help="命令行交互式预测")
    subparsers.add_parser("serve", help="启动 FastAPI HTTP 预测服务")

    args = parser.parse_args()

    if args.action == "process":
        from preprocess.process import process

        process(resplit=not args.no_resplit)
    elif args.action == "train":
        from runner.train import train

        train(freeze_bert=args.freeze_bert, resume=not args.no_resume)
    elif args.action == "evaluate":
        from runner.evaluate import run_evaluation

        run_evaluation(split=args.split)
    elif args.action == "predict":
        from runner.predict import run_predict

        run_predict()
    elif args.action == "serve":
        from web.app import run_app

        run_app()


if __name__ == "__main__":
    main()
