#-----------------------------------------------
import optimization
import config as cfg
#-----------------------------------------------

mymodel = optimization.GeneticAlgorithm( cfg.DIM
                                        ,cfg.STEPSIZE
                                        ,cfg.GENERATION
                                        ,cfg.POPNUMBER
                                        ,cfg.PARENTNUMBER
                                        ,cfg.CHILDRENNUMBER
                                        ,cfg.FUNCTYPE
                                        ,cfg.MINVAL
                                        ,cfg.MAXVAL)
mymodel.main()
print('Done')