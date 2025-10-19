from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
import numpy as np
import torch
import json
import csv
import networkx as nx
from torch_geometric.utils import to_networkx

def flatten_list(nested_list):
    flat_list = []
    for item in nested_list:
        if isinstance(item, list):  # アイテムがリストなら、再帰的に展開
            flat_list.extend(flatten_list(item))
        else:
            flat_list.append(item)
    return flat_list

def read_Json(fp):
    with open(fp, 'r', encoding='utf-8') as file:
        data = json.load(file)
    return data

def read_csv(file_path):
    data = []
    with open(file_path, newline='') as file:
        reader = csv.reader(file)  # タブ区切りの場合、delimiter='\t'を使用
        for row in reader:
            data.append([int(value) for value in row])
    return data

def plot_learning_curve(file_path, loss_values):
    # 学習曲線をプロット
    plt.figure(figsize=(10, 6))
    plt.plot(loss_values, marker='o', linestyle='-', color='b')
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.xticks(range(len(loss_values)))  # x軸の目盛りを設定
    plt.grid()

    # グラフをファイルに保存
    plt.savefig(file_path)  # 指定されたファイル名で保存
    plt.close()  # プロットを閉じる

def plot_predictions(true_labels, predicted_values, file_path):
    # R²を計算
    r_squared = r2_score(true_labels, predicted_values)

    # プロット
    plt.figure(figsize=(8, 8))
    plt.scatter(true_labels, predicted_values, color='blue', label='Predicted values')
    plt.plot([min(true_labels), max(true_labels)], [min(true_labels), max(true_labels)], 
             color='red', linestyle='--', label='y=x line')

    # ラベルとタイトルの設定
    plt.xlabel('Prediction')
    plt.ylabel('Labels')
    plt.title(f'Prediction vs True Labels (R² = {r_squared:.2f})')
    plt.legend()
    plt.grid()
    plt.axis('equal')  # x軸とy軸のスケールを同じにする
    plt.xlim(min(true_labels) - 1, max(true_labels) + 1)
    plt.ylim(min(true_labels) - 1, max(true_labels) + 1)

    # プロットをファイルに保存
    plt.savefig(file_path)
    plt.close()  # プロットを閉じる

def write_two_lists_to_csv(list1, list2, filename, header):
    if len(list1) != len(list2):
        raise ValueError("リストの長さが一致していません")
    
    with open(filename, "w", newline='') as f:
        writer = csv.writer(f)
        if header:
            writer.writerow(header)
        for v1, v2 in zip(list1, list2):
            writer.writerow([v1, v2])

def write_three_lists_to_csv(list1, list2, list3, filename, header):
    if len(list1) != len(list2) or len(list1) != len(list3):
        raise ValueError("リストの長さが一致していません")
    
    with open(filename, "w", newline='') as f:
        writer = csv.writer(f)
        if header:
            writer.writerow(header)
        for v1, v2, v3 in zip(list1, list2, list3):
            writer.writerow([v1, v2, v3])

def write_five_lists_to_csv(list1, list2, list3, list4, list5, filename, header):
    if not (len(list1) == len(list2) == len(list3) == len(list4) == len(list5)):
        raise ValueError("リストの長さが一致していません")
    
    with open(filename, "w", newline='') as f:
        writer = csv.writer(f)
        if header:
            writer.writerow(header)
        for v1, v2, v3, v4, v5 in zip(list1, list2, list3, list4, list5):
            writer.writerow([v1, v2, v3, v4, v5])

def relative_error_loss_pyg(pred, target, batch, epsilon, max_error=10):
    """
    pred:   [num_nodes, 1] or [num_nodes]
    target: [num_nodes, 1] or [num_nodes]
    batch:  [num_nodes] （各ノードが属するバッチ番号）
    """
    pred = pred.view(-1)
    target = target.view(-1)
    batch = batch.view(-1)

    # 相対誤差を計算（真値が小さすぎる場合の不安定さを回避）
    rel_error = torch.abs(pred - target) / (torch.abs(target) + epsilon)

    # 大きすぎる相対誤差を抑制（例: 外れ値の影響を制限）
    rel_error = torch.clamp(rel_error, min=0.0, max=max_error)

    num_graphs = batch.max().item() + 1
    graph_errors = []

    for i in range(num_graphs):
        mask = (batch == i)
        if mask.sum() > 0:
            mean_error = rel_error[mask].mean()
            graph_errors.append(mean_error)
    
    return torch.stack(graph_errors).mean(),graph_errors

def relative_loss(y_pred, y_true, epsilon=1e-15, max_rel_error=10.0):
    """
    y_pred: 予測値 (Tensor)
    y_true: 真値 (Tensor)
    epsilon: 真値が0に近い時の除算安定化項
    max_rel_error: 相対誤差の上限値（clamp）
    """

    # 相対誤差を計算（真値が小さすぎる場合の不安定さを回避）
    rel_error = torch.abs(y_pred - y_true) / (torch.abs(y_true) + epsilon)

    # 大きすぎる相対誤差を抑制（例: 外れ値の影響を制限）
    rel_error = torch.clamp(rel_error, min=0.0, max=max_rel_error)

    # 平均誤差として出力
    return rel_error.mean()

def mse_loss_pyg(pred, target, batch):
    """
    pred:   [num_nodes, 1] or [num_nodes]
    target: [num_nodes, 1] or [num_nodes]
    batch:  [num_nodes] （各ノードが属するバッチ番号）
    """
    pred = pred.view(-1)
    target = target.view(-1)
    batch = batch.view(-1)

    squared_error = (pred - target) ** 2

    num_graphs = batch.max().item() + 1
    graph_errors = []

    for i in range(num_graphs):
        mask = (batch == i)
        if mask.sum() > 0:
            mean_error = squared_error[mask].mean()
            graph_errors.append(mean_error)
    
    return torch.stack(graph_errors).mean(), graph_errors

def CalB(A, NodeData, ElementData):
    TotalElementNumber = ElementData.shape[0]
    Bx = np.zeros(TotalElementNumber)
    By = np.zeros(TotalElementNumber)

    for ele in range(TotalElementNumber):
        Material = ElementData[ele, 0]
        e = ElementData[ele, 1:4].astype(int)  # 節点番号（intにキャスト）

        c = np.zeros(3)
        d = np.zeros(3)

        for i in range(3):
            j = (i + 1) % 3
            k = (i + 2) % 3
            c[i] = NodeData[e[j], 1] - NodeData[e[k], 1]  # y座標
            d[i] = NodeData[e[k], 0] - NodeData[e[j], 0]  # x座標

        delta = 0.5 * (c[0]*d[1] - c[1]*d[0])  # 三角形の面積

        for i in range(3):
            Bx[ele] += 0.5 * (d[i] * A[e[i]]) / delta
            By[ele] -= 0.5 * (c[i] * A[e[i]]) / delta

    return Bx, By

def CalB_v2(A, NodeData, ElementData):
    e = ElementData[:, 1:4].astype(int)   # (nElem, 3)
    x = NodeData[e, 0]  # (nElem, 3)
    y = NodeData[e, 1]  # (nElem, 3)

    # j,k の組み合わせで差をとる
    c = np.stack([y[:,1]-y[:,2], y[:,2]-y[:,0], y[:,0]-y[:,1]], axis=1)
    d = np.stack([x[:,2]-x[:,1], x[:,0]-x[:,2], x[:,1]-x[:,0]], axis=1)

    delta = 0.5*(c[:,0]*d[:,1] - c[:,1]*d[:,0])  # (nElem,)

    A_e = A[e]  # (nElem, 3)
    A_e = A_e.squeeze(-1)

    Bx = 0.5*np.sum(d * A_e, axis=1) / delta
    By = -0.5*np.sum(c * A_e, axis=1) / delta

    return Bx, By


def Paraview_Bvector_Acontour(filename, A, Bx, By, NodeData, ElementData):
    with open(filename, 'w') as f:
        TotalNodeNumber = NodeData.shape[0]
        TotalElementNumber = ElementData.shape[0]

        f.write("# vtk DataFile Version 2.0\n")
        f.write("Title Data\n")
        f.write("ASCII\n")
        f.write("DATASET UNSTRUCTURED_GRID\n")

        # 節点座標出力
        f.write(f"POINTS {TotalNodeNumber} float\n")
        for i in range(TotalNodeNumber):
            x, y = NodeData[i][0], NodeData[i][1]
            z = NodeData[i][2] if NodeData.shape[1] > 2 else 0.0
            f.write(f"{x:.16f} {y:.16f} {z:.16f}\n")

        # セル情報出力（三角形）
        f.write(f"CELLS {TotalElementNumber} {4 * TotalElementNumber}\n")
        for i in range(TotalElementNumber):
            n1, n2, n3 = ElementData[i, 1:4]
            f.write(f"3 {n1} {n2} {n3}\n")

        # セルタイプ（5は三角形）
        f.write(f"CELL_TYPES {TotalElementNumber}\n")
        f.writelines("5\n" for _ in range(TotalElementNumber))

        # スカラー出力（節点ごとのA）
        f.write(f"POINT_DATA {TotalNodeNumber}\n")
        f.write("SCALARS A float\n")
        f.write("LOOKUP_TABLE default\n")
        for val in A:
            f.write(f"{val.item():.16f}\n")

        # ベクトル出力（要素ごとのBx, By）
        f.write(f"CELL_DATA {TotalElementNumber}\n")
        f.write("VECTORS BxBy float\n")
        for i in range(TotalElementNumber):
            f.write(f"{Bx[i].item():.16f} {By[i].item():.16f} 0.0\n")

def Paraview_Acontour(filename, Potential, NodeData, ElementData):
    with open(filename, "w") as fp:
        numnode = NodeData.shape[0]
        numele = ElementData.shape[0]

        fp.write("# vtk DataFile Version 2.0\n")
        fp.write("material\n")
        fp.write("ASCII\n")
        fp.write("DATASET UNSTRUCTURED_GRID\n")

        # POINTS
        fp.write(f"POINTS {numnode} float\n")
        for i in range(numnode):
            fp.write(f"{NodeData[i][0]:.15f} {NodeData[i][1]:.15f} {NodeData[i][2]:.15f}\n")

        # CELLS
        fp.write(f"CELLS {numele} {4 * numele}\n")
        for i in range(numele):
            fp.write(f"3 {ElementData[i][1]} {ElementData[i][2]} {ElementData[i][3]}\n")

        # CELL_TYPES
        fp.write(f"CELL_TYPES {numele}\n")
        for _ in range(numele):
            fp.write("5\n")  # 5 = triangle

        # POINT_DATA
        fp.write(f"POINT_DATA {numnode}\n")
        fp.write("SCALARS point_data float\n")
        fp.write("LOOKUP_TABLE default\n")
        for i in range(numnode):
            fp.write(f"{float(Potential[i]):.15f}\n")


def plot_pyg_graph(data, pos_list, node_values, vmin, vmax, save_path="graph.png"):
    """
    PyGのData型をnetworkxグラフに変換し、ノード値に基づくカラーマップ付きで可視化・保存する関数。

    Parameters
    ----------
    data : torch_geometric.data.Data
        PyGのグラフデータ
    pos_list : list or np.ndarray
        ノードの位置座標 [(x0, y0), (x1, y1), ...]
    node_values : list or np.ndarray
        ノードごとのスカラー値
    vmin : float
        カラーマップの最小値
    vmax : float
        カラーマップの最大値
    save_path : str
        画像を保存するパス
    """
    # NetworkXグラフに変換
    G = to_networkx(data, to_undirected=True)

    # カラーマップ用データ
    node_values = np.array(node_values)

    # 描画
    plt.figure(figsize=(30, 25))
    nx.draw(
        G,
        pos=pos_list,
        node_color=node_values,
        cmap=plt.cm.jet,
        vmin=vmin,
        vmax=vmax,
        with_labels=True,
        node_size=400,
        edge_color="gray"
    )
    nx.draw_networkx_labels(G, pos_list, font_size=0.5, font_color="black")
    plt.colorbar(plt.cm.ScalarMappable(cmap=plt.cm.jet, norm=plt.Normalize(vmin=vmin, vmax=vmax)))
    plt.savefig(save_path, dpi=300)
    plt.close()