import numpy as np
import config as cfg
import toolbox as tb
import copy
import torch
from torch_geometric.data import Data

def graph(id, g, node_np, element_np, graph, index, mask, gmat, den):
    "全体像-------------------"
    "g->ガウス関数計算->要素の材料番号更新->グラフのテンプレートを読む->要素の材料番号をノードにあてはめる->pygのdataにする"
    f_mask         = (gmat @ g) / den                                                          # (Ne_mask,)
    material       = np.full(mask.shape[0], cfg.ID_AIR, dtype=int)
    material[mask] = np.where(f_mask >= 0, cfg.ID_IRON, cfg.ID_AIR)
    element_renew  = np.concatenate((material.reshape(mask.shape[0],1),element_np[:,1:]),axis=1)
    # material_map = {cfg.ID_AIR: 0, cfg.ID_IRON: 1, cfg.ID_COIL: 2}  # それ以外は 3
    # tb.write_material_vtk("../results/material.vtk", node, element_new, material_map)
    node            = copy.copy(graph['nodes'])
    receivers       = copy.copy(graph['receivers'])
    senders         = copy.copy(graph['senders'])
    pos_list        = node
    dict_coordinate = {}
    list_iron       = []
    "ノードへの材料番号割り当て操作----------------"
    for i in range(node_np.shape[0]):
            material_list = []
            for j in range(len(index[i])):
                material_list.append(material[index[i][j]])

            material_onehot = tb.get_onehot(material_list) 
            if material_onehot == [1, 0, 0, 0, 0]:
                list_iron.append(i)

            node[i].append(material_onehot)
            node[i] = tb.flatten_list(node[i])
            dict_coordinate[i] = tuple(node[i][:2]) 
    "torchのtensorに変換する操作------------------"
    x          = torch.tensor(node, dtype=torch.float)
    y          = torch.empty(x.shape[0])                      #ダミー真値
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

    return data


