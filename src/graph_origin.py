import numpy as np
import config as cfg
import toolbox as tb
import copy
import torch
from torch_geometric.data import Data

def graph(id, g, node_np, element_np, graph, index, mask, mask_coil, gmat, den):
    "全体像-------------------"
    "g->ガウス関数計算->要素の材料番号更新->グラフのテンプレートを読む->要素の材料番号をノードにあてはめる->pygのdataにする"
    f_mask          = (gmat @ g) / den                                                          # (Ne_mask,)
    material        = np.full(mask.shape[0], cfg.ID_AIR, dtype=int)
    material[mask]  = np.where(f_mask >= 0, cfg.ID_IRON, cfg.ID_AIR)
    mask_core       = np.zeros_like(mask, dtype=bool)
    mask_core[mask] = (f_mask >= 0)

    print(mask_coil)
    exit(1)
    element_renew   = np.concatenate((material.reshape(mask.shape[0],1),element_np[:,1:]),axis=1)
    # material_map = {cfg.ID_AIR: 0, cfg.ID_IRON: 1, cfg.ID_COIL: 2}  # それ以外は 3
    # tb.write_material_vtk("../results/material.vtk", node, element_new, material_map)
    node            = copy.deepcopy(graph['nodes'])
    receivers       = graph['receivers']
    senders         = graph['senders']
    pos_list        = node_np
    list_iron       = []
    "ノードへの材料番号割り当て操作----------------"
    node_onehot5, class_id, list_iron = build_node_onehot5_from_ragged(
        index_list=index,                 # ← いまのラグ配列
        material_elem=material,           # ← 要素ごとの基底材料ID (0/1/2)
        one_based=False                   # ← 1始まりなら True に
    )
    nodes_base = np.asarray(node,dtype=np.float32)[:, 0, :]  
    x_np = np.hstack([nodes_base, node_onehot5.astype(np.float32)]) 
    "torchのtensorに変換する操作------------------"
    x   = torch.from_numpy(x_np)
    y          = torch.empty(x.shape[0],1)                      #ダミー真値
    edge_index = torch.tensor([senders,receivers],dtype=torch.long)
    pos        = torch.tensor(pos_list,dtype=torch.float)
    pos        = pos.squeeze(1)
      # min-max正規化
    x_min             = x.min(dim=0, keepdim=True).values
    x_max             = x.max(dim=0, keepdim=True).values
    denom             = x_max - x_min
    denom[denom == 0] = 1.0
    x_normed          = (x - x_min) / denom
    "pygのdataに変換する操作-----------------------"
    data                 = Data(x=x_normed, edge_index=edge_index, y=y, pos = pos)
    sample_data          = data
    data.individual_id   = id
    data.iron_node_index = list_iron
    "鉄要素の面積算出------------------------------"
    delta = tb.cal_delta(node_np, element_np)
    delta_target = delta[mask_core].sum()

    return data,delta_target

def build_node_onehot5_from_ragged(index_list, material_elem, one_based=False):
    """
    index_list: 長さNのリスト。index_list[i] はノードiが属する要素IDのリスト（可変長）。
    material_elem: (E,) 各要素の『基底材料ID』(0=鉄,1=空気,2=ｺｲﾙ)
    one_based: index_listの要素IDが1始まりなら True（内部で0始まりに補正）

    返り値:
      node_onehot5: (N, 5) int8（あなたの5クラスone-hot）
      class_id:     (N,)   int8（クラスID: 0..4）
      list_iron:    list   （{鉄}のみのノードのインデックス）
    """
    IRON, AIR, COIL = cfg.ID_IRON, cfg.ID_AIR, cfg.ID_COIL
    CLASS_LEN = 5

    N = len(index_list)

    # --- 1) ラグ配列を連結して rows, cols を作る ---
    lengths = np.fromiter((len(lst) for lst in index_list), count=N, dtype=np.int64)
    if lengths.sum() == 0:
        # 全ノードが空（要素に一切属さない）→全ノードが不正ケース
        print("全ノードが要素に属していません（indexが全て空）。")
        raise SystemExit(1)

    rows = np.repeat(np.arange(N, dtype=np.int64), lengths)        # 連結後のノード側インデックス
    cols = np.concatenate(index_list).astype(np.int64, copy=False) # 連結した要素ID

    if one_based:
        cols -= 1  # 1始まり → 0始まり
    if (cols < 0).any() or (cols >= len(material_elem)).any():
        bad = cols[(cols < 0) | (cols >= len(material_elem))][:10]
        print("要素IDが範囲外です（例）:", bad.tolist())
        raise SystemExit(1)

    # --- 2) ノード×基底材料(3種) presence を集約 ---
    base_ids = material_elem[cols].astype(np.int64)       # rows/cols と対応する基底材料ID（0/1/2）
    node_base_presence = np.zeros((N, 3), dtype=np.int8)  # (N,3) 0/1
    # 出現した (node i, material k) に 1 を立てる（重複ヒットしても最大で1）
    np.maximum.at(node_base_presence, (rows, base_ids), 1)

    # --- 3) 3bit エンコード → 5クラスへ写像 ---
    b_iron = node_base_presence[:, 0]
    b_air  = node_base_presence[:, 1]
    b_coil = node_base_presence[:, 2]
    code3  = (b_iron << 0) + (b_air << 1) + (b_coil << 2)
    # 許可: 1:{鉄}→0, 2:{空気}→1, 4:{ｺｲﾙ}→2, 3:{鉄+空気}→3, 6:{空気+ｺｲﾙ}→4
    lut = np.full(8, -1, dtype=np.int8)
    lut[1] = 0; lut[2] = 1; lut[4] = 2; lut[3] = 3; lut[6] = 4
    class_id = lut[code3]  # (N,)

    # 想定外を検出：{鉄+ｺｲﾙ}=5, {鉄+空気+ｺｲﾙ}=7, 何も無し=0
    bad_mask = (class_id < 0)
    if np.any(bad_mask):
        bad_codes = np.unique(code3[bad_mask])
        print("未知/非対応の材料組合せコード:", bad_codes.tolist(),
              "  (許可: 1:{鉄},2:{空気},4:{ｺｲﾙ},3:{鉄+空気},6:{空気+ｺｲﾙ})")
        raise SystemExit(1)

    # --- 4) 5クラスone-hot と 鉄オンリーのインデックス ---
    node_onehot5 = np.zeros((N, CLASS_LEN), dtype=np.int8)
    node_onehot5[np.arange(N), class_id.astype(np.int64)] = 1
    list_iron = np.flatnonzero(class_id == 0).tolist()

    return node_onehot5, class_id, list_iron


