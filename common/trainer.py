import time
from common.abstraction.train_unit import TrainUnit
from common.abstraction.eval_unit import EvalUnit
from common.abstraction.logger import LoggerBase
from common.abstraction.checkpoint_saver import CheckPointSaverBase


class TrainerBase:
    def __init__(self,
                 args,
                 train_unit : TrainUnit, 
                 eval_unit : EvalUnit, 
                 logger : LoggerBase, 
                 checkpoint_saver : CheckPointSaverBase):
        self.args = args
        self.train_unit = train_unit
        self.eval_unit = eval_unit
        self.logger = logger
        self.checkpoint_saver = checkpoint_saver
    
    def execute(self):
        pass

class BasicTriner(TrainerBase):
    def __init__(self,
                 args, 
                 train_unit : TrainUnit, 
                 eval_unit : EvalUnit, 
                 logger : LoggerBase, 
                 checkpoint_saver : CheckPointSaverBase):
        super().__init__(args,train_unit, eval_unit, logger, checkpoint_saver)


    def execute(self):
        start_epoch = 0
        best_acc = 0.0
        last_epoch = start_epoch - 1
        for epoch in range(start_epoch, self.args.epochs):
            t0 = time.time()

            train_metrics = self.train_unit.train_one_epoch()

            test_metrics = self.eval_unit.evaluate()
            last_epoch = epoch

            dt = time.time() - t0

            self.logger.log_epoch(
                epoch,
                train_metrics['loss'],
                train_metrics['acc'],
                test_metrics['loss'],
                test_metrics['acc'],
                dt
            )
        if last_epoch >= start_epoch:
            self.checkpoint_saver.save_checkpoint(
                path=self.args.out_dir / "checkpoint.pt",
                model=self.train_unit.model,
                optimizer=self.train_unit.optimizer,
                epoch=last_epoch,
                best_acc=best_acc,
                config=vars(self.args),
            )


class IntermittentLoggingTrainer(TrainerBase):
    def __init__(self, train_unit, eval_unit, logger, checkpoint_saver):
        super().__init__(train_unit, eval_unit, logger, checkpoint_saver)
    def execute(self):
        print("intermittent logging")
