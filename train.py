import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from pprint import pprint
import shutil
import inspect
from configs.config import parser
from dataset.data_module import DataModule
from lightning_tools.callbacks import add_callbacks
from models.RADAR import R2GenGPT
from lightning.pytorch import seed_everything
import lightning.pytorch as pl

from lightning.pytorch.strategies import DDPStrategy

ddp_strategy = DDPStrategy(find_unused_parameters=True)

 
def train(args):
    dm = DataModule(args)
    callbacks = add_callbacks(args)

    trainer = pl.Trainer(
        devices=args.devices,
        num_nodes=args.num_nodes,
        accelerator=args.accelerator,
        precision=args.precision,
        val_check_interval = args.val_check_interval,
        limit_val_batches = args.limit_val_batches,
        max_epochs = args.max_epochs,
        num_sanity_val_steps = args.num_sanity_val_steps,
        accumulate_grad_batches=args.accumulate_grad_batches,
        callbacks=callbacks["callbacks"], 
        logger=callbacks["loggers"],
        strategy=ddp_strategy
    )

    if args.ckpt_file is not None:
        model = R2GenGPT.load_from_checkpoint(args.ckpt_file, strict=False)
    else:
        model = R2GenGPT(args)

    if args.test:
        trainer.test(model, datamodule=dm)
    elif args.validate:
        trainer.validate(model, datamodule=dm)
    else:
        trainer.fit(model, datamodule=dm)

def main():
    args = parser.parse_args()
    os.makedirs(args.savedmodel_path, exist_ok=True)
    
    if not args.test and not args.validate:
        try:
            model_src_file = inspect.getfile(R2GenGPT)
            shutil.copy(model_src_file, args.savedmodel_path)
            shutil.copy(__file__, args.savedmodel_path)
            print(f"Backup: Model file and train.py saved to {args.savedmodel_path}")
        except Exception as e:
            print(f"Backup Warning: Could not save script files. {e}")
    else:
        print("Skipping code backup (Test/Validation mode).")

    pprint(vars(args))
    seed_everything(42, workers=True)
    train(args)

if __name__ == '__main__':
    main()