"""Train the improved models with seed 0 (same as baseline) and write results/.

Saves curves.csv, summary.csv, and predictions.csv for the Streamlit app.
Predictions come from the model with the best validation RMSE (all seed 0).
"""
import copy
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, GCNConv, SAGEConv, global_mean_pool

ELEMENTS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P"]
HYBRIDS = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3]
MODELS = {"GCN": GCNConv, "GraphSAGE": SAGEConv, "GAT": GATConv}
CFG = dict(hidden=128, n_layers=3, lr=0.001, epochs=200, weight_decay=0.0)
SEED = 0  # same seed as the baseline


def atom_features(a):
    sym = a.GetSymbol()
    f = [float(sym == e) for e in ELEMENTS]
    f.append(float(sym not in ELEMENTS))
    f.append(float(a.GetDegree()))
    f.append(float(a.GetFormalCharge()))
    f.append(float(a.GetTotalNumHs()))
    f += [float(a.GetHybridization() == h) for h in HYBRIDS]
    f.append(float(a.GetIsAromatic()))
    f.append(float(a.IsInRing()))
    f.append(a.GetMass() / 100.0)
    return f


def mol_descriptors(mol):
    return [
        Descriptors.MolWt(mol),
        rdMolDescriptors.CalcTPSA(mol),
        rdMolDescriptors.CalcNumRings(mol),
        rdMolDescriptors.CalcNumHBD(mol),
        rdMolDescriptors.CalcNumRotatableBonds(mol),
        Crippen.MolLogP(mol),
    ]


class GNN(torch.nn.Module):
    def __init__(self, Conv, in_dim, n_desc, hidden=128, n_layers=3):
        super().__init__()
        dims = [in_dim] + [hidden] * n_layers
        self.convs = torch.nn.ModuleList(
            [Conv(dims[i], dims[i + 1]) for i in range(n_layers)]
        )
        self.head = torch.nn.Sequential(
            torch.nn.Linear(hidden + n_desc, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, 1),
        )

    def forward(self, data):
        x = data.x
        for conv in self.convs:
            x = F.relu(conv(x, data.edge_index))
        x = global_mean_pool(x, data.batch)
        x = torch.cat([x, data.desc], dim=1)
        return self.head(x).squeeze(-1)


def rmse(model, loader):
    model.eval()
    with torch.no_grad():
        errors = torch.cat([model(batch) - batch.y for batch in loader])
    return (errors ** 2).mean().sqrt().item()


def train_one(name, Conv, seed, cfg, train_loader, val_loader, test_loader, n_atom, n_desc):
    torch.manual_seed(seed)
    model = GNN(Conv, n_atom, n_desc, cfg["hidden"], cfg["n_layers"])
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10)

    rows, best_val, best_state = [], float("inf"), None
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            loss = F.mse_loss(model(batch), batch.y)
            loss.backward()
            optimizer.step()
        tr, va = rmse(model, train_loader), rmse(model, val_loader)
        scheduler.step(va)
        rows.append({"model": name, "epoch": epoch, "train_rmse": tr, "val_rmse": va})
        if va < best_val:
            best_val, best_state = va, copy.deepcopy(model.state_dict())
        if epoch % 50 == 0 or epoch == 1:
            print(f"  {name} epoch {epoch:3d}  val {va:.3f}  best {best_val:.3f}")

    model.load_state_dict(best_state)
    final = {
        "model": name,
        "seed": seed,
        "train_rmse": rmse(model, train_loader),
        "val_rmse": rmse(model, val_loader),
        "test_rmse": rmse(model, test_loader),
    }
    return rows, final, model


def main():
    df = pd.read_csv("data/delaney-processed.csv").rename(columns={
        "Compound ID": "name",
        "measured log solubility in mols per litre": "logS",
        "Molecular Weight": "mol_weight",
        "Number of H-Bond Donors": "h_donors",
        "Number of Rings": "rings",
        "Number of Rotatable Bonds": "rot_bonds",
        "Polar Surface Area": "psa",
    })
    df["smiles"] = df["smiles"].str.strip()

    graphs = []
    for mol_idx, (s, y) in enumerate(zip(df["smiles"], df["logS"])):
        mol = Chem.MolFromSmiles(s)
        x = [atom_features(a) for a in mol.GetAtoms()]
        edges = []
        for b in mol.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            edges += [[i, j], [j, i]]
        graphs.append(Data(
            x=torch.tensor(x, dtype=torch.float),
            edge_index=torch.tensor(edges, dtype=torch.long).t().reshape(2, -1),
            y=torch.tensor([y], dtype=torch.float),
            desc=torch.tensor([mol_descriptors(mol)], dtype=torch.float),
            mol_idx=mol_idx,
        ))

    n_atom = graphs[0].x.shape[1]
    n_desc = graphs[0].desc.shape[1]

    torch.manual_seed(0)
    order = torch.randperm(len(graphs)).tolist()
    train_idx, val_idx, test_idx = order[:900], order[900:1014], order[1014:]
    train_set = [graphs[i] for i in train_idx]
    val_set = [graphs[i] for i in val_idx]
    test_set = [graphs[i] for i in test_idx]
    split_of = {i: "train" for i in train_idx}
    split_of.update({i: "val" for i in val_idx})
    split_of.update({i: "test" for i in test_idx})

    train_desc = torch.cat([g.desc for g in train_set])
    desc_mean = train_desc.mean(0, keepdim=True)
    desc_std = train_desc.std(0, keepdim=True).clamp(min=1e-6)
    for g in graphs:
        g.desc = (g.desc - desc_mean) / desc_std

    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=200)
    test_loader = DataLoader(test_set, batch_size=200)

    print(f"training all models with SEED={SEED}")
    curves_rows, summary_rows = [], []
    best_model, best_meta, best_val = None, None, float("inf")
    for name, Conv in MODELS.items():
        rows, final, model = train_one(
            name, Conv, SEED, CFG, train_loader, val_loader, test_loader, n_atom, n_desc)
        curves_rows += rows
        summary_rows.append(final)
        print(name, "seed", SEED,
              "| val", round(final["val_rmse"], 3),
              "| test", round(final["test_rmse"], 3))
        if final["val_rmse"] < best_val:
            best_val = final["val_rmse"]
            best_model = model
            best_meta = final

    curves = pd.DataFrame(curves_rows)
    summary = pd.DataFrame(summary_rows)[["model", "train_rmse", "val_rmse", "test_rmse"]]
    print("best for predictions:", best_meta["model"], "seed", best_meta["seed"],
          "| val", round(best_meta["val_rmse"], 3))

    loader = DataLoader(graphs, batch_size=200, shuffle=False)
    best_model.eval()
    idxs, ys, preds = [], [], []
    with torch.no_grad():
        for batch in loader:
            pred = best_model(batch)
            idxs.append(batch.mol_idx.cpu())
            ys.append(batch.y.cpu())
            preds.append(pred.cpu())
    idxs = torch.cat(idxs).numpy()
    measured = torch.cat(ys).numpy()
    predicted = torch.cat(preds).numpy()
    order_idx = np.argsort(idxs)
    idxs, measured, predicted = idxs[order_idx], measured[order_idx], predicted[order_idx]

    predictions = df.loc[idxs, ["name", "smiles", "logS", "mol_weight", "h_donors",
                                "rings", "rot_bonds", "psa"]].reset_index(drop=True)
    predictions = predictions.rename(columns={"logS": "measured"})
    predictions["predicted"] = predicted
    predictions["error"] = predictions["predicted"] - predictions["measured"]
    predictions["abs_error"] = predictions["error"].abs()
    predictions["split"] = [split_of[int(i)] for i in idxs]
    predictions["model"] = best_meta["model"]
    predictions["seed"] = best_meta["seed"]

    os.makedirs("results", exist_ok=True)
    curves.to_csv("results/curves.csv", index=False)
    summary.to_csv("results/summary.csv", index=False)
    predictions.to_csv("results/predictions.csv", index=False)
    # drop multi-seed file if it still exists from earlier runs
    old = "results/summary_by_seed.csv"
    if os.path.exists(old):
        os.remove(old)
        print("removed", old)
    print("wrote results/curves.csv, results/summary.csv")
    print("wrote results/predictions.csv", predictions.shape,
          predictions["split"].value_counts().to_dict())
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
