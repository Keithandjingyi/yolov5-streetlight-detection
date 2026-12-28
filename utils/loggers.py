# YOLOv5 by Ultralytics, GPL-3.0. Local-only teaching adaptation, 2026-12-28.
"""Keep the CSV layout used by YOLOv5 v7.0, without online experiment trackers."""
import csv

from utils.plots import plot_images, plot_labels, plot_results


class Loggers:
    keys = (
        'train/box_loss', 'train/obj_loss', 'train/cls_loss',
        'metrics/precision', 'metrics/recall', 'metrics/mAP_0.5', 'metrics/mAP_0.5:0.95',
        'val/box_loss', 'val/obj_loss', 'val/cls_loss', 'x/lr0', 'x/lr1', 'x/lr2',
    )

    def __init__(self, save_dir, opt):
        self.save_dir = save_dir
        self.plots = not opt.noplots and not opt.evolve

    def on_pretrain_routine_end(self, labels, names):
        if self.plots:
            plot_labels(labels, names, self.save_dir)

    def on_train_batch_end(self, model, ni, imgs, targets, paths, vals):
        if self.plots and ni < 3:
            plot_images(imgs, targets, paths, self.save_dir / f'train_batch{ni}.jpg')

    def on_fit_epoch_end(self, vals, epoch, best_fitness, fi):
        path = self.save_dir / 'results.csv'
        with path.open('a', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            if stream.tell() == 0:
                writer.writerow(('epoch', *self.keys))
            writer.writerow((epoch, *(float(v) for v in vals)))

    def on_train_end(self, last, best, epoch, results):
        if self.plots:
            plot_results(file=self.save_dir / 'results.csv')
