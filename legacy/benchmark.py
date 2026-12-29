"""Replay the original attention model with fold-local preprocessing on CPU."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold

from .attention import FeatureAttentionNet


def transform(train, valid):
    """Match original z-scores and dummy_na=True, using only fold-training statistics."""
    numeric = train.select_dtypes(include=np.number).columns
    mu, sd = train[numeric].mean(), train[numeric].std().replace(0, 1)

    def encode(frame):
        frame = frame.copy()
        frame[numeric] = (frame[numeric] - mu) / sd
        return pd.get_dummies(frame.fillna(0), dummy_na=True).astype('float32')

    x = encode(train)
    v = encode(valid).reindex(columns=x.columns, fill_value=0)
    return torch.tensor(x.values), torch.tensor(v.values, dtype=torch.float32)


def run(seed, epochs, folds, output):
    path = Path(__file__).resolve().parents[1] / '01_Data/02_DataSet_Kaggle_House'
    train = pd.read_csv(path / 'kaggle_house_pred_train.csv')
    target = train.pop('SalePrice').to_numpy()
    ids = train.pop('Id')
    oof = np.empty(len(train))
    stats = []
    for k, (tr, va) in enumerate(KFold(folds, shuffle=True, random_state=seed).split(train)):
        torch.manual_seed(seed + k)
        x, v = transform(train.iloc[tr], train.iloc[va])
        y = torch.tensor(target[tr, None], dtype=torch.float32)
        net = FeatureAttentionNet(x.shape[1], hidden_dim=128)
        optimizer = torch.optim.Adam(net.parameters(), lr=5)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(x, y), batch_size=128, shuffle=True
        )
        for epoch in range(epochs):
            for features, labels in loader:
                optimizer.zero_grad()
                loss = torch.nn.functional.mse_loss(net(features), labels)
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            oof[va] = net(v).flatten().clamp(min=1).numpy()
        score = np.sqrt(np.mean(np.log(oof[va] / target[va]) ** 2))
        print('fold', k + 1, 'log RMSE', round(score, 6), flush=True)
        stats.append(score)
    result = dict(epochs=epochs, seed=seed, folds=folds, fold_log_rmse=stats,
                  oof_log_rmse=float(np.sqrt(np.mean(np.log(oof / target) ** 2))),
                  torch_version=str(torch.__version__), threads=torch.get_num_threads())
    print(result)
    output.mkdir(exist_ok=True, parents=True)
    pd.DataFrame({'Id': ids, 'prediction': oof}).to_csv(output / 'attention_oof.csv', index=False)
    (output / 'attention.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--output', type=Path, default=Path('outputs'))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be positive')
    run(**vars(args))
