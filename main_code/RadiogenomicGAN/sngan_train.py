import torch
from torch import optim
from torch import nn
from utils import *
import os
import random
from model import net_G, net_D

# added
import datetime
import time
from tensorboardX import SummaryWriter
import matplotlib.pyplot as plt
import numpy as np
import params
from tqdm import tqdm
from FID import FID3D  # Import the FID3D class


# Seed
seed = 123
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
random.seed(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

def save_train_log(writer, loss_D, loss_G, itr):
    scalar_info = {}
    for key, value in loss_G.items():
        scalar_info['train_loss_G/' + key] = value

    for key, value in loss_D.items():
        scalar_info['train_loss_D/' + key] = value

    for tag, value in scalar_info.items():
        writer.add_scalar(tag, value, itr)


def save_val_log(writer, loss_D, loss_G, itr):
    scalar_info = {}
    for key, value in loss_G.items():
        scalar_info['val_loss_G/' + key] = value

    for key, value in loss_D.items():
        scalar_info['val_loss_D/' + key] = value

    for tag, value in scalar_info.items():
        writer.add_scalar(tag, value, itr)


def trainer(args):
    # added for output dir
    save_file_path = params.output_dir + '/' + args.model_name
    print(save_file_path)  # ../outputs/dcgan
    if not os.path.exists(save_file_path):
        os.makedirs(save_file_path)

    # for using tensorboard
    if args.logs:
        model_uid = datetime.datetime.now().strftime("%d-%m-%Y-%H-%M-%S")
        # writer = SummaryWriter(params.output_dir+'/'+args.model_name+'/'+model_uid+'_'+args.logs+'/logs')
        writer = SummaryWriter(params.output_dir + '/' + args.model_name + '/' + args.logs + '/logs')

        image_saved_path = params.output_dir + '/' + args.model_name + '/' + args.logs + '/images'
        model_saved_path = params.output_dir + '/' + args.model_name + '/' + args.logs + '/models'
        fid_loss_saved_path = params.output_dir + '/' + args.model_name + '/' + args.logs + '/fid_loss'
        if not os.path.exists(image_saved_path):
            os.makedirs(image_saved_path)
        if not os.path.exists(model_saved_path):
            os.makedirs(model_saved_path)
        if not os.path.exists(fid_loss_saved_path):
            os.makedirs(fid_loss_saved_path)

    # datset define
    # dsets_path = args.input_dir + args.data_dir + "train/"
    dsets_path = params.data_dir 
    # if params.cube_len == 64:
    #     dsets_path = params.data_dir + params.model_dir + "30/train64/"

    print(dsets_path)  # ../volumetric_data/chair/30/train/

    train_dsets = ShapeNetDataset(dsets_path, args, "train")
    # val_dsets = ShapeNetDataset(dsets_path, args, "val")

    train_dset_loaders = torch.utils.data.DataLoader(train_dsets, batch_size=params.batch_size, shuffle=True,
                                                     num_workers=1,drop_last=True)
    # val_dset_loaders = torch.utils.data.DataLoader(val_dsets, batch_size=args.batch_size, shuffle=True, num_workers=1)

    dset_len = {"train": len(train_dsets)}
    dset_loaders = {"train": train_dset_loaders}
    # print (dset_len["train"])

    # model define
    D = net_D(args)
    G = net_G(args)

    # print total number of parameters in a model
    # x = sum(p.numel() for p in G.parameters() if p.requires_grad)
    # print (x)
    # x = sum(p.numel() for p in D.parameters() if p.requires_grad)
    # print (x)

    D_solver = optim.Adam(D.parameters(), lr=params.d_lr, betas=params.beta)
    # D_solver = optim.SGD(D.parameters(), lr=args.d_lr, momentum=0.9)
    G_solver = optim.Adam(G.parameters(), lr=params.g_lr, betas=params.beta)

    D.to(params.device)
    G.to(params.device)

    # Hinge Loss
    criterion_D = nn.ReLU()
    criterion_G = nn.L1Loss()  # 正确实例化

    # Initialize FID calculator
    fid_calculator = FID3D(params.device)

    itr_val = -1
    itr_train = -1

    #create empty list to store loss values
    G_losses = []
    D_losses = []
    FID_scores = []  # To store FID scores

    cons = []
    for epoch in range(params.epochs):

        start = time.time()

        for phase in ['train']:
            if phase == 'train':
                # if args.lrsh:
                #     D_scheduler.step()
                D.train()
                G.train()
            else:
                D.eval()
                G.eval()

            running_loss_G = 0.0
            running_loss_D = 0.0
            running_loss_adv_G = 0.0

            for i, XB in enumerate(tqdm(dset_loaders[phase])):

                # if phase == 'val':
                #     itr_val += 1

                if phase == 'train':
                    itr_train += 1
                X = XB[0]
                BTF = XB[1]
                file_name = XB[2]
                # print ('X',X)
                X = X.to(params.device)

                # BTF = torch.tensor(BTF).to(torch.long)
                BTF = BTF.to(params.device)

                # print ('btf',BTF)
                batch = X.size()[0]

                Z = generateZ(args, batch)

                # ============= Train the discriminator =============#
                D = D.float()

                d_real = D(X, BTF)
                # print('X',X.size())
                # print('d_real',d_real.size())

                G = G.float()
                fake = G(Z, BTF)
                # print('fake',fake.size())

                d_fake = D(fake, BTF)

                # Hinge Loss for Discriminator
                d_real_loss = torch.mean(criterion_D(1.0 - d_real))
                d_fake_loss = torch.mean(criterion_D(1.0 + d_fake))
                d_loss = d_real_loss + d_fake_loss

                # no deleted
                d_real_acu = torch.ge(d_real.squeeze(), 0.5).float()
                d_fake_acu = torch.le(d_fake.squeeze(), 0.5).float()
                # print('d_real_acu',d_real_acu.size())
                # print('d_fake_acu',d_fake_acu.size())

                d_total_acu = torch.mean(torch.stack((d_real_acu, d_fake_acu), 0))

                if d_total_acu < params.d_thresh:
                    D.zero_grad()
                    d_loss.backward()
                    D_solver.step()

                # =============== Train the generator ===============#

                Z = generateZ(args, batch)

                # print (X)
                fake = G(Z, BTF)  # generated fake: 0-1, X: 0/1
                d_fake = D(fake, BTF)
                
                # Hinge Loss for Generator
                adv_g_loss = -torch.mean(d_fake)

                # recon_g_loss = criterion_D(fake, X)
                # print('fake',fake.size(), 'X',X.size())
                recon_g_loss = criterion_G(fake, X)
                # g_loss = recon_g_loss + params.adv_weight * adv_g_loss
                g_loss = adv_g_loss

                if args.local_test:
                    # print('Iteration-{} , D(x) : {:.4} , G(x) : {:.4} , D(G(x)) : {:.4}'.format(itr_train, d_loss.item(), recon_g_loss.item(), adv_g_loss.item()))
                    print('Iteration-{} , D(x) : {:.4}, D(G(x)) : {:.4}'.format(itr_train, d_loss.item(),
                                                                                adv_g_loss.item()))

                D.zero_grad()
                G.zero_grad()
                g_loss.backward()
                G_solver.step()

                # =============== logging each 10 iterations ===============#

                running_loss_G += recon_g_loss.item() * X.size(0)
                running_loss_D += d_loss.item() * X.size(0)
                running_loss_adv_G += adv_g_loss.item() * X.size(0)

                if args.logs:
                    loss_G = {
                        'adv_loss_G': adv_g_loss,
                        'recon_loss_G': recon_g_loss,
                    }

                    loss_D = {
                        'adv_real_loss_D': d_real_loss,
                        'adv_fake_loss_D': d_fake_loss,
                    }

                    # if itr_val % 10 == 0 and phase == 'val':
                    #     save_val_log(writer, loss_D, loss_G, itr_val)

                    if itr_train % 10 == 0 and phase == 'train':
                        save_train_log(writer, loss_D, loss_G, itr_train)

            # =============== each epoch save model or save image ===============#
            epoch_loss_G = running_loss_G / dset_len[phase]
            epoch_loss_D = running_loss_D / dset_len[phase]
            epoch_loss_adv_G = running_loss_adv_G / dset_len[phase]

            end = time.time()
            epoch_time = end - start

            print('Epochs-{} ({}) , D(x) : {:.4}, D(G(x)) : {:.4}, L1loss : {:.4}'.format(epoch, phase, epoch_loss_D, epoch_loss_adv_G,epoch_loss_G))
            print('Elapsed Time: {:.4} min'.format(epoch_time / 60.0))

            # Calculate FID score every few epochs (e.g., every 5 epochs)
            fid_score = None
            if (epoch + 1) % 5 == 0:
                # Generate a batch of fake samples for FID calculation
                with torch.no_grad():
                    Z = generateZ(args, params.batch_size)
                    BTF_sample = BTF[:params.batch_size]  # Use conditions from the last batch
                    fake_samples = G(Z, BTF_sample)
                    # Calculate FID between real and fake samples from the last batch
                    fid_score = fid_calculator.calculate_fid_from_tensors(X, fake_samples)
                    FID_scores.append(fid_score)
                    print('Epochs-{} FID Score: {:.4f}'.format(epoch, fid_score))
                    
                    # Log FID score to tensorboard
                    if args.logs:
                        writer.add_scalar('FID Score', fid_score, epoch)

            if (epoch + 1) % params.model_save_step == 0:
                print('model_saved, images_saved...')
                torch.save(G.state_dict(), model_saved_path + f'/G_{epoch}.pth')
                torch.save(D.state_dict(), model_saved_path + f'/D_{epoch}.pth')

                samples = fake.cpu().data[:1].squeeze().numpy()
                sample_name = file_name[0]
                # print('all-fake',fake.cpu().data.squeeze().numpy().shape)
                condition = BTF.cpu().data[:1].squeeze().numpy()
                cons.append(condition)
                # print('condition', condition)
                # print(condition.shape)
                # print (samples.shape)
                # image_saved_path = '../images'
                SavePloat_Voxels(samples, sample_name,image_saved_path, epoch)

            G_losses.append(epoch_loss_adv_G)
            D_losses.append(epoch_loss_D)

    # print(cons)
    np.savetxt("conditions.csv", cons, delimiter=",")

    # Save FID scores to file
    if args.logs:
        np.savetxt(fid_loss_saved_path + "/fid_scores.csv", FID_scores, delimiter=",")

    #Plotting loss curve
    plt.plot(G_losses, label='Generator Loss')
    plt.plot(D_losses, label='Discriminator Loss')
    plt.legend()
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    if args.logs:
        plt.savefig(fid_loss_saved_path + '/loss_curve.png')
    else:
        plt.savefig('loss_curve.png')
    
    # Plot FID scores if any were calculated
    if FID_scores:
        plt.figure()
        plt.plot(range(4, len(FID_scores)*5+4, 5), FID_scores, label='FID Score')  # Starting from epoch 4 (first calculated at epoch 5)
        plt.legend()
        plt.xlabel('Epoch')
        plt.ylabel('FID Score')
        if args.logs:
            plt.savefig(fid_loss_saved_path + '/fid_curve.png')
        else:
            plt.savefig('fid_curve.png')