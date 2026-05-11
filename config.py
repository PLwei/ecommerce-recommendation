# 数据路径
RAW_DATA_PATH = './data/raw/tianchi_mobile_recommend_train_user.csv'
PROCESSED_DIR = './data/processed'

# 模型超参数
EMBED_DIM = 64
MAX_SEQ_LEN = 50
NUM_HEADS = 4
NUM_LAYERS = 1
NUM_EXPERTS = 3
DROPOUT = 0.1

# 训练超参数
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
EPOCHS = 10
EARLY_STOP_PATIENCE = 3
WEIGHT_DECAY = 1e-5

# 设备
DEVICE = 'cuda'