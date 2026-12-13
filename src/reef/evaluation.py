"""Validation metrics for the daily research forecaster."""
import torch


class ForecastErrors:
    """Compare SST forecasts and last-observation persistence on the same cells."""

    def __init__(self, horizon):
        self.count = torch.zeros(horizon, dtype=torch.long)
        self.sse = torch.zeros(horizon, dtype=torch.float64)
        self.absolute = torch.zeros_like(self.sse)
        self.persistence_sse = torch.zeros_like(self.sse)

    def update(self, prediction, batch, mean, std):
        mask = batch["target_valid"]
        target = batch["target"].double()
        error = (prediction.double() - target) * std
        persistence = batch["last_sst"][:, None].double() - (target * std + mean)
        axes = (0, 2, 3)
        self.count += mask.sum(dim=axes)
        self.absolute += error.masked_fill(~mask, 0).abs().sum(dim=axes)
        for total, residual in ((self.sse, error), (self.persistence_sse, persistence)):
            values = residual.masked_fill(~mask, 0)
            if not torch.isfinite(values).all():
                raise ValueError("Non-finite SST error on valid validation support")
            total += values.square().sum(dim=axes)

    def summary(self):
        if not self.count.sum():
            raise ValueError("No valid validation targets")
        return {
            "val_rmse_celsius": float((self.sse.sum() / self.count.sum()).sqrt()),
            "val_mae_celsius": float(self.absolute.sum() / self.count.sum()),
            "val_skill": float(1-self.sse.sum()/self.persistence_sse.sum()) if self.persistence_sse.sum() else None,
            "val_persistence_rmse_celsius": float((self.persistence_sse.sum() / self.count.sum()).sqrt()),
            "val_by_lead": [
                {"day": i + 1, "count": n,
                 "mae_celsius": float(self.absolute[i] / n) if n else None,
                 "skill": float(1-self.sse[i]/self.persistence_sse[i]) if self.persistence_sse[i] else None,
                 "rmse_celsius": float((self.sse[i] / n).sqrt()) if n else None,
                 "persistence_rmse_celsius": float((self.persistence_sse[i] / n).sqrt()) if n else None}
                for i, n in enumerate(self.count.tolist())
            ],
        }
