m = 1e-3

#設計領域
P4X = 540*m
P4Y = 0.0*m
P5X = 540*m
P5Y = 540*m
P6X = 0.0*m
P6Y = 540*m
P7X = 40*m
P7Y = 0.0*m
P8X = 40*m
P8Y = 40*m
P9X = 0.0*m
P9Y = 40*m

#材料設定
ID_IRON = 0
ID_AIR  = 1
ID_COIL = 2

#GAの設定
# DIM             = 64
# STEPSIZE        = 2.5
# GENERATION      = 10
# POPNUMBER       = 100
# PARENTNUMBER    = 10
# CHILDRENNUMBER  = 20
# FUNCTYPE        = 'FEM'
# MINVAL          = -5.12
# MAXVAL          = 5.12

DIM             = 64
STEPSIZE        = 2.5
GENERATION      = 100
POPNUMBER       = 1000
PARENTNUMBER    = 100
CHILDRENNUMBER  = 200
FUNCTYPE        = 'FEM'
MINVAL          = -5.12
MAXVAL          = 5.12

