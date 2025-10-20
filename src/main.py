from Gene import Gene
import graph as gh
import toolbox as tb
import config as cfg
import numpy as np

DIM     = 64
MIN_VAL = -5.12
MAX_VAL = 5.12
PTH_MESH     = "../data/template_mesh.json"
PTH_GRAPH    = "../data/template_graph.json"
PTH_GAUSSIAN = "../data/gaussian_center.csv"
PTH_INDEX    = "../data/element_index.csv"
ID_SHEILD    = "0gen_0ind"

mesh                 = tb.read_Json(PTH_MESH)
graph                = tb.read_Json(PTH_GRAPH)
index                = tb.read_csv(PTH_INDEX)
gene_ex01            = Gene(DIM, MIN_VAL, MAX_VAL)
node,element         = np.array(mesh['Node'])[:,:2],np.array(mesh['Element'])
gx, gy               = tb.cal_gravity(node, element)
m1                   = (gx >  0)   & (gx <  cfg.P5X) & (gy >  cfg.P8Y) & (gy <  cfg.P6Y)
m2                   = (gx >  cfg.P7X)& (gx <  cfg.P4X) & (gy >  cfg.P7Y) & (gy <  cfg.P8Y)
mask                 =  m1 | m2  
gaussian_centers     = np.asarray(tb.read_csv_float(PTH_GAUSSIAN))
gaussian_matrix, den = tb.precompute_G0(gx, gy, mask, gaussian_centers, dtype=np.float32)

gh.graph(ID_SHEILD, gene_ex01.gene(), node, element, graph, index, mask, gaussian_matrix, den)