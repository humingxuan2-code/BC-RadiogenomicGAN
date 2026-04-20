import torch
torch.cuda.set_device(0)
epochs = 1500
batch_size = 8
soft_label = False # 默认为false
adv_weight = 0
d_thresh = 0.8
z_dim = 200
z_dis = "norm"
model_save_step = 5
g_lr = 0.00001 #默认为0.000025    
d_lr = 0.00001
# beta = (0.5, 0.999) #默认
beta = (0.0, 0.9)
cube_len = 128
leak_value = 0.2
bias = False
btf_feature_dim = 19 #btf feature dim

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#device = torch.device('cpu')

# #Top
# data_dir = '../matched_sideview/'
# model_dir = 'chair/'
# BTF_dir = '../btf/top/BTF_side_top25newunicoxexpx0.05.csv'
# test_dir= '../btf/top/Mu_paired_test_top25newunicoxexpx0.05.csv'
# test_weight_epoche = '624' #D和G的权重文件对应的epoch
# output_dir = '../new_outputs'
# images_dir = '../test_outputs'
# visualized = '../visualization'

# #origin
# data_dir = '../matched_sideview/'
# model_dir = 'chair/'
# BTF_dir = '../btf/origin/BTF_side_unicoxexpx0.05.csv'
# test_dir= '../btf/origin/Mu_paired_test_unicoxexpx0.05.csv'
# test_weight_epoche = '404' #D和G的权重文件对应的epoch
# output_dir = '../new_outputs'
# images_dir = '../test_outputs'
# visualized = '../visualization'

# #820-001
# data_dir = '../matched_sideview/'
# model_dir = 'chair/'
# BTF_dir = '../btf/8_20_001/BTF_side_unicoxexpx0.01_8_20.csv'
# test_dir= '../btf/8_20_001/Mu_paired_test_unicoxexpx0.01_8_20.csv'
# test_weight_epoche = '674' #D和G的权重文件对应的epoch
# output_dir = '../new_outputs'
# images_dir = '../test_outputs'
# visualized = '../visualization'

#820-005
data_dir = r'D:\pro\BC_RadiogenomicGAN\rmi_data\percentile'
# model_dir = 'chair/'
BTF_dir = r'D:\pro\new_npy_with_target_features.csv'
# test_dir= r'D:\pro\new_npy_with_features.csv'
test_dir= r'D:\pro\add_samples.csv'
test_weight_epoche = '1499' #D和G的权重文件对应的epoch
output_dir = '../'
# images_dir = '../test_outputs'
# visualized = r'D:\pro\data\999'
 


def print_params():
    l = 16
    print(l * '*' + 'hyper-parameters' + l * '*')

    print('epochs =', epochs)
    print('batch_size =', batch_size)
    print('soft_labels =', soft_label)
    print('adv_weight =', adv_weight)
    print('d_thresh =', d_thresh)
    print('z_dim =', z_dim)
    print('z_dis =', z_dis)
    print('model_images_save_step =', model_save_step)
    # print('data =', model_dir)
    print('device =', device)
    print('g_lr =', g_lr)
    print('d_lr =', d_lr)
    print('cube_len =', cube_len)
    print('leak_value =', leak_value)
    print('bias =', bias)

    print(l * '*' + 'hyper-parameters' + l * '*')