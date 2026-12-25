import argparse
import os
import random
import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.manifold import TSNE

from utils_HSI import (get_device, accuracy, str2bool, reports, split_train_test_set_tr_num, generate_data_even,
                       get_loss_line, get_cls_map, createImageCubes_even, createImageCubes_odd, generate_data_odd,
                       sampling_train_test, sampling_all, Draw_Classification_Map_Bg, Draw_Classification_Map)
import datasets
from torch.utils.data import DataLoader
import time
import pandas as pd
from tqdm import tqdm
from torchinfo import summary
from models import (GSCVit, RSSAN, HybridSN, SSFTT, network, CTMixer, SPRN, CLMGnet, SSEFN,
                    spectralformer, morphFormer, A2S2KResNet, mctgcl)


def load_hyper(arg, seeds):
    data, label, num_class = datasets.loadData(arg.dataset, num_components=arg.components)
    data_shape = data.shape  # (h, w, dim)
    print(data_shape)
    print(label.shape)

    # padding
    # patch_length = int(arg.spatial_size // 2)
    patch_length = int((args.spatial_size - 1) // 2)
    padded_data = np.lib.pad(data, ((patch_length, patch_length), (patch_length, patch_length), (0, 0)),
                             'constant', constant_values=0)
    bands = data_shape[-1]
    number_of_class = np.max(label)
    print("bands: {}, num_of_class: {}".format(bands, number_of_class))
    labels = label.reshape((label.shape[0] * label.shape[1]))
    labels = labels.astype(np.int32)

    train_indices, test_indices = split_train_test_set_tr_num(labels, arg.dataset, arg.tr_num, seeds)

    train_size, test_size = len(train_indices), len(test_indices)
    """"val_size, train_size, test_size, total_size = (len(val_indices), len(train_indices),
                                                   len(test_indices), len(total_indices))
    (x_all, x_train, x_val, x_test, y_all,
     y_train, y_val, y_test) = generate_data(train_size, train_indices, test_size, test_indices, val_size, val_indices,
                                             total_size, total_indices, data, patch_length, padded_data, bands, labels)"""
    # x_train, x_test, y_train, y_test = generate_data_even(train_size, train_indices, test_size, test_indices, data,
    #                                                       patch_length, padded_data, bands, labels)
    x_train, x_test, y_train, y_test = generate_data_odd(train_size, train_indices, test_size, test_indices, data,
                                                         patch_length, padded_data, bands, labels)
    # x_pca, y_all = createImageCubes_even(data, label, windowSize=arg.spatial_size)
    # x_pca, y_all = createImageCubes_odd(data, label, windowSize=arg.spatial_size)
    # total_size = len(y_all)
    """print("val_size：{}, train_size: {}, test_size: {}, all_size {}\nval_data_shape: {}, train_data_shape: {},"
          "test_data_shape: {}, all_data_shape: {}".format(val_size, train_size, test_size, total_size, x_val.shape,
                                                           x_train.shape, x_test.shape, x_all.shape))"""
    # x_pca = x_pca.reshape(-1, args.spatial_size, args.spatial_size, bands, 1)
    x_train = x_train.reshape(-1, args.spatial_size, args.spatial_size, bands, 1)
    x_test = x_test.reshape(-1, args.spatial_size, args.spatial_size, bands, 1)
    print("train_size: {}, test_size: {}\ntrain_data_shape: {},"
          "test_data_shape: {}".format(train_size, test_size,
                                       x_train.shape, x_test.shape))

    """train_hyper = datasets.HISDataset((np.transpose(x_train, (0, 3, 1, 2)).astype(np.float32), y_train),
                                      True, True, True)
    test_hyper = datasets.HISDataset((np.transpose(x_test, (0, 3, 1, 2)).astype(np.float32), y_test),
                                     False, False, False)
    full_hyper = datasets.HISDataset((np.transpose(x_all, (0, 3, 1, 2)).astype(np.float32), y_all),
                                     False, False, False)"""
    train_hyper = datasets.HyperDataset((np.transpose(x_train, (0, 4, 3, 1, 2)).astype(np.float32), y_train), None)
    test_hyper = datasets.HyperDataset((np.transpose(x_test, (0, 4, 3, 1, 2)).astype(np.float32), y_test), None)
    # full_hyper = datasets.HyperDataset((np.transpose(x_pca, (0, 4, 3, 1, 2)).astype(np.float32), y_all), None)
    kwargs = {'num_workers': 0, 'pin_memory': True}
    train_loader = DataLoader(train_hyper, batch_size=arg.tr_bsize, shuffle=True,
                              generator=torch.Generator().manual_seed(seeds), **kwargs)
    test_loader = DataLoader(test_hyper, batch_size=arg.te_bsize, shuffle=False,
                             generator=torch.Generator().manual_seed(seeds), **kwargs)
    # full_loader = DataLoader(full_hyper, batch_size=arg.te_bsize, shuffle=False,
    #                          generator=torch.Generator().manual_seed(seeds), **kwargs)
    return train_loader, test_loader, number_of_class, bands, label, data


def validation(model, val_loader, device):
    num_correct = 0.
    total_num = 0.
    model.eval()
    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(val_loader):
            images, targets = images.to(device), targets.to(device)
            outputs = model(images)
            _, outputs = torch.max(outputs, dim=1)
            for output, target in zip(outputs, targets):
                num_correct = num_correct + (output.item() == target.item())
                total_num = total_num + 1
    overall_acc = num_correct / total_num
    return overall_acc


def train(train_loader, model, ce_criterion, optimizer, epoch, use_cuda):
    model.train()
    acc = np.ones((len(train_loader))) * -1000.0
    losses = np.ones((len(train_loader))) * -1000.0
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        print('\repoch:' + str(epoch + 1) + '  |  progress: ' + str(batch_idx + 1) + '/' + str(len(train_loader)),
              end=" ")
        inputs, targets = inputs.to(use_cuda), targets.to(use_cuda).long()
        outputs = model(inputs)
        loss1 = ce_criterion(outputs, targets)
        loss = loss1
        losses[batch_idx] = loss.item()
        acc[batch_idx] = accuracy(outputs.data, targets.data)[0].item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    # val_acc = validation(model, val_loader, use_cuda)
    return np.average(losses), np.average(acc)


def test(test_loader, model, ce_criterion, use_cuda):
    model.eval()
    acc = np.ones((len(test_loader))) * -1000.0
    losses = np.ones((len(test_loader))) * -1000.0
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(tqdm(test_loader, desc="Testing", ncols=100)):
            inputs, targets = inputs.to(use_cuda), targets.to(use_cuda).long()
            outputs = model(inputs)
            losses[batch_idx] = ce_criterion(outputs, targets).item()
            acc[batch_idx] = accuracy(outputs.data, targets.data, topk=(1, 0))[0].item()
    return np.average(losses), np.average(acc)


def predicts(full_loder, model, use_cuda):
    model.eval()
    predicted = []
    labels_list = []
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(full_loder):
            inputs = inputs.to(use_cuda)
            pred = model(inputs)
            predicted.extend(pred.cpu().numpy())
            labels_list.extend(targets.numpy())
    return np.array(predicted), np.array(labels_list)

def predict(full_loder, model, use_cuda):
    model.eval()
    predicted = []
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(full_loder):
            inputs = inputs.to(use_cuda)
            pred = model(inputs)
            predicted.extend(pred.cpu().numpy())
    return np.array(predicted)


def CenterClipper(cc_criterion):
    cc_criterion.weightcenters.data.clamp_(0, 1)


def adjust_learning_rate(optimizer, epoch, arg):
    lr = arg.lr * (0.1 ** (epoch // 150)) * (0.01 ** (epoch // 225))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed) 
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main(arg, seeds, trains_loader, tests_loader, num_class, n_band, gt, data):
    seed_everything(seeds)
    print('[i] Dataset finished!')
    # use cuda
    use_cuda = get_device(arg.cuda)
    if use_cuda:
        torch.backends.cudnn.benchmark = True

    model_name = "network-{}_".format(arg.spatial_size)
    # model = morphFormer.MF('hu')
    # model = spectralformer.spectralformer(dataset='hu', patch_size=arg.spatial_size)
    # model = SPRN.SPRN(dataset='hu')
    # model = CTMixer.ctmixer('ip', arg.spatial_size)
    model = network.SMT(num_classes=num_class, n_bands=n_band, heads=arg.num_heads, group_spatial=arg.block_spatial,
                        input_dim=arg.in_planes, dim_heads=arg.dim_head, patch_size=arg.spatial_size)
    # model = SSFTT.ssftt(dataset='hu')
    # model = HybridSN.hybridsn(dataset='flt')
    # model = RSSAN.RSSan(dataset='hu', patch_size=arg.spatial_size)
    # model = GSCVit.gscvit('flt')
    # model = A2S2KResNet.A2S2K_ResNet('hu')
    # model = mctgcl.MCTGCL('hu')
    # model = CLMGnet.clMGnet('hu')
    # model = DBCTNet.dbct('ip')
    # model = SSEFN.ssefn('ip')
    for batch_idx, (inputs, targets) in enumerate(trains_loader):
        if batch_idx == 0:
            summary(model, input_size=(128, 1, 30, 15, 15), device='cpu')
            parameters = sum([layer.numel() for layer in model.parameters()])
            print('Total number of parameters:', parameters)
            print("output shape:", model(inputs).shape)
    if use_cuda:
        model = model.to(use_cuda)
    ce_criterion = torch.nn.CrossEntropyLoss()
    if use_cuda:
        ce_criterion = ce_criterion.to(use_cuda)
    paras = dict(model.named_parameters())
    paras_group = []
    for k, v in paras.items():
        if 'swl' in k:
            paras_group += [{'params': [v], 'weight_decay': arg.weight_decay}]
        else:
            paras_group += [{'params': [v], 'weight_decay': 0.0001}]
    optimizer = torch.optim.Adam(paras_group, lr=arg.lr, weight_decay=arg.weight_decay)
    # optimizer = torch.optim.SGD(paras_group, arg.lr, momentum=arg.momentum, nesterov=True)

    init_epoch = 0
    train_loss_list = []
    train_acc_list = []
    finally_data = []
    total_start_time = time.time()
    for epoch in range(init_epoch, arg.epochs):
        # adjust_learning_rate(optimizer, epoch, args)
        epoch_train_start_time = time.time()
        train_loss, train_acc = train(trains_loader, model, ce_criterion,
                                      optimizer, epoch, use_cuda)
        epoch_train_end_time = time.time()
        epoch_train_time = epoch_train_end_time - epoch_train_start_time
        train_loss_list.append(train_loss)
        train_acc_list.append(train_acc)
        print(f"EPOCH [{epoch + 1}], Train Loss: {train_loss:.4f}, Train Accuracy: {train_acc:.4f}, "
              f"Train time: {epoch_train_time:.2f}s")

    total_end_time = time.time()
    total_time = total_end_time - total_start_time

    print(f"Total train time: {total_time:.2f}s")

    test_start_time = time.time()
    test_loss, test_acc = test(tests_loader, model, ce_criterion, use_cuda)
    test_end_time = time.time()
    total_test_time = test_end_time - test_start_time
    print("FINAL:      LOSS", test_loss, "ACCURACY", test_acc)
    get_loss_line(train_loss_list, test_acc, model_name, arg)

    # save classification map
    # feats, labels = predicts(fulls_loader, model, use_cuda)
    # mask = labels > 0
    # feats = feats[mask]
    # labels = labels[mask]
    # tsne = TSNE(n_components=2, perplexity=30, random_state=42, n_iter=1000)
    # feats_tsne = tsne.fit_transform(feats)
    # colors = [
    #     '#000080', '#0000CD', '#0009FF', '#004DFF', '#0091FF',
    #     '#00D5FF', '#29FFCE', '#60FF97', '#97FF60', '#CEFF29',
    #     '#FFE600', '#FFA700', '#FF6800', '#FF2900', '#CD0000', '#800000'
    # ]
    # custom_cmap = ListedColormap(colors)
    # # '#29FFCE', '#60FF97', '#97FF60', '#CEFF29',
    # # '#FFE600', '#FFA700',
    # plt.figure(figsize=(8, 6))
    # scatter = plt.scatter(feats_tsne[:, 0], feats_tsne[:, 1], c=labels, cmap=custom_cmap, s=5, alpha=0.8)
    # plt.axis('off')
    # cbar = plt.colorbar(scatter, ticks=range(1, 17))
    # plt.savefig(os.path.join('Ablation_map/' + str(args.dataset) + '_TE-' + str(
    #     args.tr_percent) + '_' + model_name + '_classification-map_' + 'epoch' +
    #                          str(args.epochs) + '_' + 'OA' + str(test_acc) + '.png'), format='png')
    # plt.close()
    # prediction = np.argmax(pred, axis=1)
    # get_cls_map(model, use_cuda, fulls_loader, gt, arg, model_name, test_acc)
    # height, width, bands = data.shape
    # classification_map = np.argmax(pred, 1).reshape([height, width]) + 1
    # Draw_Classification_Map_Bg(classification_map, gt, data, "Ablation_map\\"+str(test_acc) + "Bg")
    # Draw_Classification_Map(classification_map, "Ablation_map\\"+str(test_acc) + "SA_gt")
    # Draw_Classification_Map(gt, "Ablation_map\\" + 'IP_gt')

    # save results
    # de_map = np.zeros(patchesLabels.shape, dtype=np.int32)
    # de_map[total_indices] = prediction + 1
    # de_map = np.reshape(de_map, (data_shape[0], data_shape[1]))
    # w, h = de_map.shape
    # plt.figure(figsize=[h / 100.0, w / 100.0])
    # plt.subplots_adjust(left=0, right=1, bottom=0, top=1, hspace=0, wspace=0) 
    # plt.axis('off')
    # plt.imshow(de_map, cmap='jet')
    # plt.savefig(os.path.join('Ablation_map/' + str(args.dataset) + '_tr-' + str(
    #     args.tr_percent) + '_' + model_name + '_classification-map_' + 'epoch' +
    #                          str(args.epochs) + '_' + 'OA' + str(test_acc) + '.png'), format='png')
    # plt.close()
    classification, confusion, res = reports(np.argmax(predict(tests_loader, model, use_cuda), axis=1),
                                             np.array(tests_loader.dataset.__labels__()), arg.dataset)
    str_res = np.array2string(np.array(res), max_line_width=200)
    print(str_res)
    logs = ('seed = %d, Dataset = %s, patch size = %d, tr_percent = %.2f, '
            'Loss = %.8f, Accuracy = %4.4f\nResults = %s\n') % (seeds, arg.dataset, arg.spatial_size, arg.tr_num,
                                                                test_loss, test_acc, str_res)
    with open(os.path.join('results', model_name + '.txt'), 'a') as fx:
        fx.write(logs)
    oa = res[0]
    aa = res[1]
    kappa = res[2]
    class_1 = res[3]
    class_2 = res[4]
    class_3 = res[5]
    class_4 = res[6]
    class_5 = res[7]
    class_6 = res[8]
    class_7 = res[9]
    class_8 = res[10]
    class_9 = res[11]
    class_10 = res[12]
    # class_11 = res[13]
    # class_12 = res[14]
    # class_13 = res[15]
    # class_14 = res[16]
    # class_15 = res[17]
    # class_16 = res[18]
    finally_data.append([seeds, arg.epochs, arg.tr_bsize, arg.components, test_loss, total_time, total_test_time, oa,
                         aa, kappa, sum([layer.numel() for layer in model.parameters()]), class_1, class_2, class_3,
                         class_4, class_5, class_6, class_7, class_8, class_9, class_10])
    print('第{}次实验，模型实验阶段完成！'.format(seeds + 1))
    return finally_data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PyTorch Mynetwork')
    parser.add_argument('--dataset', type=str, default='tea',
                        help='dataset (options: IP, tea, KSC, Salinas, LOK, PU)')
    parser.add_argument('--cuda', type=int, default=0,
                        help="Specify CUDA device (default to -1, which learns on CPU)")
    parser.add_argument('--epochs', default=200, type=int,
                        help='number of total epochs to run')
    parser.add_argument('--lr', '--learning-rate', default=0.001, type=float,
                        help='initial learning rate')
    parser.add_argument('--components', default=30, type=int,
                        help='dimensionality reduction')
    parser.add_argument('--tr_num', default=20, type=int,
                        help='train number of each class')
    parser.add_argument('--val_num', default=5, type=int,
                        help='val number of each class')
    parser.add_argument('--tr_percent', default=0.3, type=float,
                        help='samples of train set')
    parser.add_argument('--val_percent', default=0.1, type=float,
                        help='samples of val set')
    parser.add_argument('--tr_bsize', default=128, type=int,
                        help='mini-batch train size (default: 64)')
    parser.add_argument('--te_bsize', default=128, type=int,
                        help='mini-batch test size (default: 64)')
    parser.add_argument('--in_planes', dest='in_planes', default=128, type=int,
                        help='network CNN hidden dim')
    parser.add_argument('--dim_head', dest='dim_head', default=16, type=int,
                        help='dim_head of CST')
    parser.add_argument('--num_heads', dest='num_heads', default=8, type=int,
                        help='number of CST head')
    parser.add_argument('--spatial_size', dest='spatial_size', default=15, type=int,
                        help='spatial-spectral patch dimension')
    parser.add_argument('--block_spatial', dest='block_spatial', default=4, type=int,
                        help='block spatial')
    parser.add_argument('--momentum', default=0.9, type=float, help='momentum')
    parser.add_argument('--resume', type=str2bool, default='false')
    parser.add_argument('--seed', dest='seed', default=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], type=int, nargs='+',
                        help='random seeds')
    parser.add_argument('--weight_decay', dest='weight_decay', default=0.0001, type=float)
    args = parser.parse_args()
    all_results = []
    for round_seed in args.seed:
        torch.set_num_threads(1)
        (train_loaders, test_loaders, num_classes, n_bands, image_gt, date) = load_hyper(args, round_seed)
        results = main(args, round_seed, train_loaders, test_loaders, num_classes,
                       n_bands, image_gt, date)
        all_results.extend(results)
    OA_values = [result[7] for result in all_results]
    AA_values = [result[8] for result in all_results]
    kappa_values = [result[9] for result in all_results]
    class_1_acc = [result[11] for result in all_results]
    class_2_acc = [result[12] for result in all_results]
    class_3_acc = [result[13] for result in all_results]
    class_4_acc = [result[14] for result in all_results]
    class_5_acc = [result[15] for result in all_results]
    class_6_acc = [result[16] for result in all_results]
    class_7_acc = [result[17] for result in all_results]
    class_8_acc = [result[18] for result in all_results]
    class_9_acc = [result[19] for result in all_results]
    class_10_acc = [result[20] for result in all_results]
    # class_11_acc = [result[21] for result in all_results]
    # class_12_acc = [result[22] for result in all_results]
    # class_13_acc = [result[23] for result in all_results]
    # class_14_acc = [result[24] for result in all_results]
    # class_15_acc = [result[25] for result in all_results]
    # class_16_acc = [result[26] for result in all_results]
    std_OA = np.std(OA_values)
    std_AA = np.std(AA_values)
    std_kappa = np.std(kappa_values)
    std_class_1 = np.std(class_1_acc)
    std_class_2 = np.std(class_2_acc)
    std_class_3 = np.std(class_3_acc)
    std_class_4 = np.std(class_4_acc)
    std_class_5 = np.std(class_5_acc)
    std_class_6 = np.std(class_6_acc)
    std_class_7 = np.std(class_7_acc)
    std_class_8 = np.std(class_8_acc)
    std_class_9 = np.std(class_9_acc)
    std_class_10 = np.std(class_10_acc)
    # std_class_11 = np.std(class_11_acc)
    # std_class_12 = np.std(class_12_acc)
    # std_class_13 = np.std(class_13_acc)
    # std_class_14 = np.std(class_14_acc)
    # std_class_15 = np.std(class_15_acc)
    # std_class_16 = np.std(class_16_acc)
    avg_OA = np.mean(OA_values)
    avg_AA = np.mean(AA_values)
    avg_kappa = np.mean(kappa_values)
    avg_class_1 = np.mean(class_1_acc)
    avg_class_2 = np.mean(class_2_acc)
    avg_class_3 = np.mean(class_3_acc)
    avg_class_4 = np.mean(class_4_acc)
    avg_class_5 = np.mean(class_5_acc)
    avg_class_6 = np.mean(class_6_acc)
    avg_class_7 = np.mean(class_7_acc)
    avg_class_8 = np.mean(class_8_acc)
    avg_class_9 = np.mean(class_9_acc)
    avg_class_10 = np.mean(class_10_acc)
    # avg_class_11 = np.mean(class_11_acc)
    # avg_class_12 = np.mean(class_12_acc)
    # avg_class_13 = np.mean(class_13_acc)
    # avg_class_14 = np.mean(class_14_acc)
    # avg_class_15 = np.mean(class_15_acc)
    # avg_class_16 = np.mean(class_16_acc)
    model_names = "network-{}_".format(args.spatial_size)
    df = pd.DataFrame(all_results,
                      columns=["seed", "Epoch", "batch_size", "PCA_components", "finally_loss",
                               "total_train_time", "total_test_time", "OA", "AA", "kappa", "number of parameter",
                               "class_1", "class_2", "class_3", "class_4", "class_5", "class_6",
                               "class_7", "class_8", "class_9", "class_10"
                               ])
    with pd.ExcelWriter("experiment_results_excel/IP_experiment.xlsx", engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Training Results", index=False)
    log = ('avg_OA = %.2f, avg_AA = %.2f, avg_kappa = %.2f\n'
           'std_OA = %.2f, std_AA = %.2f, std_kappa = %.2f\n'
           'std_class1 = %.2f, std_class2 = %.2f, std_class3 = %.2f\n'
           'std_class4 = %.2f, std_class5 = %.2f, std_class6 = %.2f\n'
           'std_class7 = %.2f, std_class8 = %.2f, std_class9 = %.2f\n'
           'std_class10 = %.2f\n'
           'avg_class1 = %.2f, avg_class2 = %.2f, avg_class3 = %.2f\n'
           'avg_class4 = %.2f, avg_class5 = %.2f, avg_class6 = %.2f\n'
           'avg_class7 = %.2f, avg_class8 = %.2f, avg_class9 = %.2f\n'
           'avg_class10 = %.2f\n') % (avg_OA, avg_AA, avg_kappa,
                                      std_OA, std_AA, std_kappa,
                                      std_class_1, std_class_2, std_class_3,
                                      std_class_4, std_class_5, std_class_6,
                                      std_class_7, std_class_8, std_class_9,
                                      std_class_10,
                                      avg_class_1, avg_class_2, avg_class_3,
                                      avg_class_4, avg_class_5, avg_class_6,
                                      avg_class_7, avg_class_8, avg_class_9,
                                      avg_class_10
                                      )
    with open(os.path.join('results', model_names + '.txt'), 'a') as f:
        f.write(log)
