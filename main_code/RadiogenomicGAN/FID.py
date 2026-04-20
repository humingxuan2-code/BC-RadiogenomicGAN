import os
import torch
import numpy as np
from pytorch_fid import fid_score
from Med3D.setting import parse_opts
from Med3D.model import generate_model
import torch.nn as nn
import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"


class FID3D:
    def __init__(self, device=None):
        """
        Initialize FID3D calculator
        Args:
            device: torch device to use for calculations
        """
        if device is None:
            self.device = torch.device("cpu")
        else:
            self.device = device
            
        self.med3d_net = self.load_med3d_backbone().to(self.device)
        self.med3d_net.eval()
        
    def load_med3d_backbone(self):
        """Load the Med3D backbone model"""
        # establish settings
        sets = parse_opts()
        sets.resume_path = r'D:\pro\BC_RadiogenomicGAN\resnet_10_23dataset.pth'
        sets.target_type = "normal"
        sets.phase = 'test'
        sets.no_cuda = False if torch.cuda.is_available() and self.device.type == 'cuda' else True
        sets.model_depth = 10
        sets.resnet_shortcut = 'B'
        sets.input_D =32
        sets.input_W = 128
        sets.input_H = 128
        # Fix the gpu_id issue
        if not hasattr(sets, 'gpu_id') or sets.gpu_id is None:
            sets.gpu_id = [0] if not sets.no_cuda else []

        # retrieving pre-trained model
        checkpoint = torch.load(sets.resume_path, map_location=self.device)
        net, _ = generate_model(sets)
        net_dict = net.state_dict()

        from collections import OrderedDict
        new_state_dict = OrderedDict()
        state_dict = checkpoint['state_dict']


        

        for k, v in state_dict.items():
            # Check if the key needs to be prefixed with 'module.'
            # print(f"Checking key: {k}")
            if k in net_dict:
                new_state_dict[k] = v
            elif 'module.' + k in net_dict:
                new_state_dict['module.' + k] = v
            # Also check the reverse - if k has 'module.' prefix but net_dict doesn't
            elif k.startswith('module.') and k[7:] in net_dict:
                new_state_dict[k[7:]] = v

        net_dict.update(new_state_dict)
        net.load_state_dict(net_dict)

        # Extract backbone (first 8 layers)
        # net_backbone = nn.Sequential(*[list(net.children())[i] for i in range(8)])
        num_children = len(list(net.children()))
        num_layers_to_extract = min(8, num_children)
        print(f"Extracting first {num_layers_to_extract} layers out of {num_children}")
        net_backbone = nn.Sequential(*[list(net.children())[i] for i in range(num_layers_to_extract)])
        return net_backbone

    def normalise_image_med3d(self, in_batch):
        """
        Normalize image batch for Med3D
        Args:
            in_batch: input batch tensor
        Returns:
            normalized batch tensor
        """
        batch_size = in_batch.shape[0]
        channel_size = in_batch.shape[1]
        z = in_batch.shape[2]
        y = in_batch.shape[3]
        x = in_batch.shape[4]
        in_batch_flat = in_batch.reshape(batch_size, -1)
        mean = torch.mean(in_batch_flat, dim=1)
        std = torch.std(in_batch_flat, dim=1)

        mean = mean[:, None, None, None, None].repeat(1, 1, z, x, y)
        std = std[:, None, None, None, None].repeat(1, 1, z, x, y)

        # transforms mean and std to have batch_size, channel_size and z,x,y dimensions
        out = (in_batch - mean) / std
        return out

    def extract_features(self, folder_path):
        """
        Extract features from 3D images in a folder
        Args:
            folder_path: path to folder containing 3D images
        Returns:
            features array
        """
        files = os.listdir(folder_path)
        act_arr = []
        
        with torch.no_grad():
            for file in files:
                curr_arr = np.load(os.path.join(folder_path, file))
                torch_arr = torch.from_numpy(curr_arr).float()

                # import numpy array as torch object
                x = torch.as_tensor(torch_arr).to(self.device)

                # reshape array
                x = x.reshape(1, 1, x.shape[0], x.shape[1], x.shape[2])
                tmp_act = self.med3d_net(self.normalise_image_med3d(x))

                channels_to_use = tmp_act.shape[1]
                act_arr.append(tmp_act[:, 0:channels_to_use].mean(dim=(2, 3, 4)))

        act_arr = torch.cat(act_arr)
        num_images = act_arr.shape[0]
        act_arr = act_arr.reshape(num_images, -1)
        return act_arr

    def calculate_stats(self, folder_path):
        """
        Calculate mean and covariance statistics for a folder of 3D images
        Args:
            folder_path: path to folder containing 3D images
        Returns:
            mean, covariance, and standard deviation
        """
        act_arr = self.extract_features(folder_path)
        mu = np.mean(act_arr.cpu().numpy(), axis=0)
        sigma = np.cov(act_arr.cpu().numpy().astype('float16'), rowvar=False)
        std_dev = np.std(act_arr.cpu().numpy().astype('float16'), axis=0)
        return mu, sigma, std_dev

    def calculate_fid(self, real_folder, fake_folder):
        """
        Calculate FID between real and fake image folders
        Args:
            real_folder: path to folder with real images
            fake_folder: path to folder with fake images
        Returns:
            FID score and standard deviation difference
        """
        mu_real, sigma_real, std_dev_real = self.calculate_stats(real_folder)
        mu_fake, sigma_fake, std_dev_fake = self.calculate_stats(fake_folder)
        
        fid_val = fid_score.calculate_frechet_distance(mu_real, sigma_real, mu_fake, sigma_fake)
        fid_sd = np.sqrt(np.sum((std_dev_real - std_dev_fake)**2))
        
        return fid_val, fid_sd

    def calculate_fid_from_tensors(self, real_tensors, fake_tensors):
        """
        Calculate FID directly from tensors (useful during training)
        Args:
            real_tensors: batch of real images as tensors
            fake_tensors: batch of fake images as tensors
        Returns:
            FID score
        """
        # Process real tensors
        real_act_arr = []
        with torch.no_grad():
            for i in range(real_tensors.shape[0]):
                x = real_tensors[i:i+1].to(self.device)
                if len(x.shape) == 4:  # Add channel dimension if missing
                    x = x.unsqueeze(1)
                tmp_act = self.med3d_net(self.normalise_image_med3d(x))
                channels_to_use = tmp_act.shape[1]
                real_act_arr.append(tmp_act[:, 0:channels_to_use].mean(dim=(2, 3, 4)))
        
        real_act_arr = torch.cat(real_act_arr)
        real_act_arr = real_act_arr.reshape(real_act_arr.shape[0], -1)
        
        # Process fake tensors
        fake_act_arr = []
        with torch.no_grad():
            for i in range(fake_tensors.shape[0]):
                x = fake_tensors[i:i+1].to(self.device)
                if len(x.shape) == 4:  # Add channel dimension if missing
                    x = x.unsqueeze(1)
                tmp_act = self.med3d_net(self.normalise_image_med3d(x))
                channels_to_use = tmp_act.shape[1]
                fake_act_arr.append(tmp_act[:, 0:channels_to_use].mean(dim=(2, 3, 4)))
        
        fake_act_arr = torch.cat(fake_act_arr)
        fake_act_arr = fake_act_arr.reshape(fake_act_arr.shape[0], -1)
        
        # Calculate statistics
        mu_real = np.mean(real_act_arr.cpu().numpy(), axis=0)
        mu_fake = np.mean(fake_act_arr.cpu().numpy(), axis=0)
        sigma_real = np.cov(real_act_arr.cpu().numpy().astype('float16'), rowvar=False)
        sigma_fake = np.cov(fake_act_arr.cpu().numpy().astype('float16'), rowvar=False)
        
        # Calculate FID
        fid_val = fid_score.calculate_frechet_distance(mu_real, sigma_real, mu_fake, sigma_fake)
        return fid_val


# For backward compatibility, keep the original functions
def load_med3d_backbone():
    fid_calculator = FID3D()
    return fid_calculator.med3d_net

def normalise_image_med3d(in_batch):
    fid_calculator = FID3D()
    return fid_calculator.normalise_image_med3d(in_batch)

def stats_from_fake_folder_3d(fake_path, device):
    fid_calculator = FID3D(device)
    return fid_calculator.calculate_stats(fake_path)

def stats_from_real_folder_3d(real_path, device):
    fid_calculator = FID3D(device)
    return fid_calculator.calculate_stats(real_path)

def fid3d(real_folder, fake_path, device):
    fid_calculator = FID3D(device)
    return fid_calculator.calculate_fid(real_folder, fake_path)


# script
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--real', default='', type=str, help="Path to real images")
    parser.add_argument('--fake', default='', type=str, help="Path to fake images")
    parser.add_argument('--cudaDevice', default='', help="cuda device number to use")
    opt = parser.parse_known_args()[0]
    args = parser.parse_args()

    if opt.cudaDevice == '':
        device = torch.device("cpu")
    else:
        device = torch.device("cuda:" + opt.cudaDevice)

    real_path = args.real
    fake_path = args.fake

    # Using the class-based approach
    fid_calculator = FID3D(device)
    fid_val, fid_sd = fid_calculator.calculate_fid(real_path, fake_path)
    
    print('#########################')
    print("FID:", fid_val, " std:", fid_sd)
    print('#########################')