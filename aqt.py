from torchao.quantization import quantize_, Int4WeightOnlyConfig
from torchao.quantization.qat import QATConfig

model=get_model()


base_config=Int4WeightOnlyConfig(group_size=32)
quantize_(model,QATConfig(base_config,step='prepare'))

train_loop(model)

quantize(model,QATConfig)