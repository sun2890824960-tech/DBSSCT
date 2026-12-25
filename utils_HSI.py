import os
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, cohen_kappa_score
from operator import truediv
import torch
import matplotlib.pyplot as plt
import spectral as spy

dataset_class_dict = {

    'PU': ["Asphalt", "Meadows", "Gravel", "Trees",
           "Painted metal sheets", "Bare Soil", "Bitumen",
           "Self-Blocking Bricks", "Shadows"],

    'IP': ["Alfalfa", "Corn-notill", "Corn-mintill", "Corn", "Grass-pasture",
           "Grass-trees", "Grass-pasture-mowed", "Hay-windrowed", "Oats", "Soybean-notill",
           "Soybean-mintill", "Soybean-clean", "Wheat", "Woods", "Buildings-Grass-Trees-Drives", "Stone-Steel-Towers"],

    'PC': ["Water", "Trees", "Asphalt", "Self-Blocking Bricks", "Bitumen", "Tiles", "Shadows",
           "Meadows", "Bare Soil"],

    'Houston13': ["Healthy grass", "Stressed grass", "Synthetic grass", "Trees", "Soil", "Water", "Residential",
                "Commercial", "Road", "Highway", "Railway", "Parking Lot1", "Parking Lot2", "Tennis court",
                "Running track"],

    'Salinas': ["Brocoli_green_weeds_1", "Brocoli_green_weeds_2", "Fallow", "Fallow_rough_plow",
                "Fallow_smooth", "Stubble", "Celery", "Grapes_untrained", "Soil_vinyard_develop",
                "Corn_senesced_green_weeds", "Lettuce_romaine_4wk", "Lettuce_romaine_5wk",
                "Lettuce_romaine_6wk", "Lettuce_romaine_7wk", "Vinyard_untrained", "Vinyard_vertical_trellis"],

    'tea': ["Masson pine", "Bamboo forest", "Tea tree", "Reed", "Rice", "Sweet potato",
            "Coriander", "Wild grass", "Pond", "Building/road"],

    'KSC': ["Scrub", "Willow swamp", "Cabbage palm hammock", "Cabbage palm/oak hammock",
            "Slash pine", "Oak/broadleaf hammock", "Hardwood swamp", "Graminoid marsh",
            "Spartina marsh", "Cattail marsh", "Salt marsh", "Mud flats", "Water"],
}


def get_device(ordinal):
    if ordinal < 0:
        print("computation on cpu")
        device = torch.device('cpu')
    elif torch.cuda.is_available():
        print("computation on cuda GPU device {}".format(ordinal))
        device = torch.device('cuda:{}'.format(ordinal))
    else:
        print("/!\\ CUDA was requested but is not available! Computation will go on CPU. /!\\")
        device = torch.device('cpu')
    return device


def index_assignment(index, row, col, pad_length):
    new_assign = {}
    for counter, value in enumerate(index):
        assign_0 = value // col + pad_length
        assign_1 = value % col + pad_length
        new_assign[counter] = [assign_0, assign_1]
    return new_assign


def select_patch(matrix, pos_row, pos_col, ex_len):
    selected_rows = matrix[range(pos_row - ex_len, pos_row + ex_len)]
    selected_patch = selected_rows[:, range(pos_col - ex_len, pos_col + ex_len)]
    return selected_patch


def select_patch_odd(matrix, pos_row, pos_col, ex_len):
    selected_rows = matrix[range(pos_row - ex_len, pos_row + ex_len + 1)]
    selected_patch = selected_rows[:, range(pos_col - ex_len, pos_col + ex_len + 1)]
    return selected_patch


def select_small_cubic(data_size, data_indices, whole_data, patch_length, padded_data, dimension):
    # (data_size, 16, 16, bands)
    small_cubic_data = np.zeros((data_size, 2 * patch_length, 2 * patch_length, dimension))
    data_assign = index_assignment(data_indices, whole_data.shape[0], whole_data.shape[1], patch_length)
    for i in range(len(data_assign)):
        small_cubic_data[i] = select_patch(padded_data, data_assign[i][0], data_assign[i][1], patch_length)
    return small_cubic_data


def select_small_cubic_odd(data_size, data_indices, whole_data, patch_length, padded_data, dimension):
    # (data_size, 13, 13, bands)
    small_cubic_data = np.zeros((data_size, 2 * patch_length + 1, 2 * patch_length + 1, dimension))
    data_assign = index_assignment(data_indices, whole_data.shape[0], whole_data.shape[1], patch_length)
    for i in range(len(data_assign)):
        small_cubic_data[i] = select_patch_odd(padded_data, data_assign[i][0], data_assign[i][1], patch_length)
    return small_cubic_data

def generate_data(train_size, train_indices, test_size, test_indices, val_size, val_indices,
                  total_size, total_indices, whole_data, patch_length, padded_data, input_dimension, gt):
    gt_all = gt[total_indices] - 1
    y_train = gt[train_indices] - 1
    y_val = gt[val_indices] - 1
    y_test = gt[test_indices] - 1

    all_data = select_small_cubic(total_size, total_indices, whole_data, patch_length, padded_data, input_dimension)
    train_data = select_small_cubic(train_size, train_indices, whole_data, patch_length, padded_data, input_dimension)
    val_data = select_small_cubic(val_size, val_indices, whole_data, patch_length, padded_data, input_dimension)

    # print(train_data.shape)
    test_data =select_small_cubic(test_size, test_indices, whole_data, patch_length, padded_data, input_dimension)
    x_train = train_data.reshape((train_data.shape[0], train_data.shape[1], train_data.shape[2], input_dimension))
    x_val = val_data.reshape((val_data.shape[0], val_data.shape[1], val_data.shape[2], input_dimension))
    x_test = test_data.reshape((test_data.shape[0], test_data.shape[1], test_data.shape[2], input_dimension))
    return all_data, x_train, x_val, x_test, gt_all, y_train, y_val, y_test


def generate_data_even(train_size, train_indices, test_size, test_indices, whole_data,
                       patch_length, padded_data, input_dimension, gt):

    y_train = gt[train_indices] - 1
    y_test = gt[test_indices] - 1

    train_data = select_small_cubic(train_size, train_indices, whole_data, patch_length, padded_data, input_dimension)
    test_data = select_small_cubic(test_size, test_indices, whole_data, patch_length, padded_data, input_dimension)
    x_train = train_data.reshape((train_data.shape[0], train_data.shape[1], train_data.shape[2], input_dimension))
    x_test = test_data.reshape((test_data.shape[0], test_data.shape[1], test_data.shape[2], input_dimension))
    return x_train, x_test, y_train, y_test


def generate_data_odd(train_size, train_indices, test_size, test_indices, whole_data,
                      patch_length, padded_data, input_dimension, gt):

    y_train = gt[train_indices] - 1
    y_test = gt[test_indices] - 1

    train_data = select_small_cubic_odd(train_size, train_indices, whole_data, patch_length, padded_data, input_dimension)
    test_data = select_small_cubic_odd(test_size, test_indices, whole_data, patch_length, padded_data, input_dimension)
    x_train = train_data.reshape((train_data.shape[0], train_data.shape[1], train_data.shape[2], input_dimension))
    x_test = test_data.reshape((test_data.shape[0], test_data.shape[1], test_data.shape[2], input_dimension))
    return x_train, x_test, y_train, y_test


def sampling(tr_proportion, val_proportion, ground_truth, seed=0):
    train = {}
    val = {}
    test = {}
    labels_loc = {}
    m = max(ground_truth)
    random_state = np.random.RandomState(seed=seed)
    for i in range(m):
        indexes = [j for j, x in enumerate(ground_truth.ravel().tolist())
                   if x == i + 1
                   ]
        random_state.shuffle(indexes)
        labels_loc[i] = indexes

        nb_train = max(int((1 - tr_proportion) * len(indexes)), 3)
        nb_val = max(int((1 - val_proportion) * len(indexes)), 3)
        nb_test = len(indexes) - nb_train - nb_val

        train[i] = indexes[:nb_train]
        val[i] = indexes[nb_train:nb_train + nb_val]
        test[i] = indexes[nb_train + nb_val:]
    train_indexes = []
    val_indexes = []
    test_indexes = []

    for i in range(m):
        train_indexes += train[i]
        val_indexes += val[i]
        test_indexes += test[i]
    random_state.shuffle(train_indexes)
    random_state.shuffle(val_indexes)
    random_state.shuffle(test_indexes)
    return train_indexes, test_indexes, val_indexes


def sampling_all(proportion, ground_truth):
    train = {}
    test = {}
    labels_loc = {}
    m = max(ground_truth)
    for i in range(m):
        indexes = [j for j, x in enumerate(ground_truth.ravel().tolist())
                   if x == i + 1
                   ]
        np.random.shuffle(indexes)
        labels_loc[i] = indexes

        if proportion != 1:
            nb_val = max(int((1- proportion) * len(indexes)), 3)
        else:
            nb_val = 0
        train[i] = indexes[:nb_val]
        test[i] = indexes[nb_val:]
    train_indexes = []
    test_indexes = []

    for i in range(m):
        train_indexes += train[i]
        test_indexes += test[i]
    return train_indexes, test_indexes


def sampling_train_test(proportion, ground_truth, seed=0):
    train = {}
    test = {}
    labels_loc = {}
    m = max(ground_truth)
    random_state = np.random.RandomState(seed=seed)
    for i in range(m):
        indexes = [j for j, x in enumerate(ground_truth.ravel().tolist())
                   if x == i + 1
                   ]
        random_state.shuffle(indexes)
        labels_loc[i] = indexes

        if proportion != 1:
            nb_val = max(int((1- proportion) * len(indexes)), 3)
        else:
            nb_val = 0
        train[i] = indexes[:nb_val]
        test[i] = indexes[nb_val:]
    train_indexes = []
    test_indexes = []

    for i in range(m):
        train_indexes += train[i]
        test_indexes += test[i]
    return train_indexes, test_indexes


def split_train_test_set(Y, dataset_name='PU', train_num=5, val_num=5, seed=0):
    if isinstance(train_num, int):
        train_num = [train_num] * len(dataset_class_dict.get(dataset_name))
    elif isinstance(train_num, list):
        pass

    if isinstance(val_num, int):
        val_num = [val_num] * len(dataset_class_dict.get(dataset_name))
    elif isinstance(val_num, list):
        pass

    n_class = Y.max()
    train_set, val_set, test_set = [], [], []

    random_state = np.random.RandomState(seed=seed)
    for i in range(1, n_class + 1):
        index = np.where(Y == i)[0]
        n_data = index.shape[0]
        random_state.shuffle(index)

        print('Preparing training samples -- ' + str(i) + '-' + str(n_class))
        if train_num[i - 1] + val_num[i - 1] > n_data:
            raise ValueError(f"Not enough samples in class {i} to split into train, val, and test sets.")
        train_set.extend(index[:train_num[i - 1]])
        val_set.extend(index[train_num[i - 1]:train_num[i - 1] + val_num[i - 1]])
        test_set.extend(index[train_num[i - 1] + val_num[i - 1]:])

    train_set, val_set, test_set = np.array(train_set), np.array(val_set), np.array(test_set)

    return train_set, val_set, test_set


def split_train_test_set_tr_num(Y, dataset_name='PU', train_num=5, seed=0):
    if isinstance(train_num, int):
        train_num = [train_num] * len(dataset_class_dict.get(dataset_name))
    elif isinstance(train_num, list):
        pass

    n_class = Y.max()
    train_set, test_set = [], []
    train_counts = {}
    test_counts = {}

    random_state = np.random.RandomState(seed=seed)
    for i in range(1, n_class + 1):
        index = np.where(Y == i)[0]
        n_data = index.shape[0]
        random_state.shuffle(index)

        if train_num[i - 1] * 2 > n_data:
            train_set.extend(index[:int(np.ceil(n_data / 2))])
            test_set.extend(index[int(np.ceil(n_data / 2)):])
            train_counts[i] = int(np.ceil(n_data / 2))
            test_counts[i] = n_data - int(np.ceil(n_data / 2))
        else:
            train_set.extend(index[:train_num[i - 1]])
            test_set.extend(index[train_num[i - 1]:])
            train_counts[i] = train_num[i - 1]
            test_counts[i] = n_data - train_num[i - 1]

    train_set, test_set = np.array(train_set), np.array(test_set)
    print("每个类别划分的训练集像素个数：")
    for class_label, count in train_counts.items():
        print(f"类别 {class_label}: {count} 个像素")
    print("每个类别划分的测试集像素个数：")
    for class_label, count in test_counts.items():
        print(f"类别 {class_label}: {count} 个像素")

    return train_set, test_set


def padWithZeros(X, margin=2):
    newX = np.zeros((X.shape[0] + 2 * margin, X.shape[1] + 2 * margin, X.shape[2]))
    x_offset = margin
    y_offset = margin
    newX[x_offset:X.shape[0] + x_offset, y_offset:X.shape[1] + y_offset, :] = X
    return newX


def createImageCubes_even(X, y, windowSize=16, removeZeroLabels=True):
    margin = int(windowSize / 2)
    zeroPaddedX = padWithZeros(X, margin=margin)
    # split patches
    patchesData = np.zeros((X.shape[0] * X.shape[1], windowSize, windowSize, X.shape[2]))
    patchesLabels = np.zeros((X.shape[0] * X.shape[1]))
    patchIndex = 0
    for r in range(margin, zeroPaddedX.shape[0] - margin):
        for c in range(margin, zeroPaddedX.shape[1] - margin):
            patch = zeroPaddedX[r - margin:r + margin, c - margin:c + margin]
            patchesData[patchIndex, :, :, :] = patch
            patchesLabels[patchIndex] = y[r - margin, c - margin]
            patchIndex = patchIndex + 1

    return patchesData, patchesLabels


def createImageCubes_odd(X, y, windowSize=5, removeZeroLabels=True):

    margin = int((windowSize - 1) / 2) 
    zeroPaddedX = padWithZeros(X, margin=margin)
    # split patches
    patchesData = np.zeros((X.shape[0] * X.shape[1], windowSize, windowSize, X.shape[2]))
    patchesLabels = np.zeros((X.shape[0] * X.shape[1]))
    patchIndex = 0
    for r in range(margin, zeroPaddedX.shape[0] - margin):
        for c in range(margin, zeroPaddedX.shape[1] - margin):
            patch = zeroPaddedX[r - margin:r + margin + 1, c - margin:c + margin + 1]
            patchesData[patchIndex, :, :, :] = patch
            patchesLabels[patchIndex] = y[r - margin, c - margin]
            patchIndex = patchIndex + 1
    if removeZeroLabels:
        patchesData = patchesData[patchesLabels > 0, :, :, :]
        patchesLabels = patchesLabels[patchesLabels > 0]
        patchesLabels -= 1

    return patchesData, patchesLabels


def accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()

    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


def AA_andEachClassAccuracy(confusion_matrix):
    counter = confusion_matrix.shape[0]
    list_diag = np.diag(confusion_matrix)
    list_raw_sum = np.sum(confusion_matrix, axis=1)
    each_acc = np.nan_to_num(truediv(list_diag, list_raw_sum))
    average_acc = np.mean(each_acc)
    return each_acc, average_acc


def reports(y_pred, y_test, name):
    classification = classification_report(y_test, y_pred)
    oa = accuracy_score(y_test, y_pred)
    confusion = confusion_matrix(y_test, y_pred)
    each_acc, aa = AA_andEachClassAccuracy(confusion)
    kappa = cohen_kappa_score(y_test, y_pred)

    return classification, confusion, list(np.round(np.array([oa, aa, kappa] + list(each_acc)) * 100, 2))


def get_loss_line(train_loss_list, test_acc, model_names, args):
    epochs = range(1, len(train_loss_list) + 1)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_loss_list, label='Training Loss', color='blue')
    plt.title('Training Over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig('Ablation_loss/' + str(args.dataset) + '_tr-' + str(
        args.tr_num) + '_'+ model_names + str(test_acc) + '_' + 'training_loss.png')


def str2bool(s):
    if s.lower() == 'true':
        return True
    elif s.lower() == 'false':
        return False
    else:
        raise RuntimeError('Boolean value expected')


def get_classification_map(y_pred, y):

    height = y.shape[0]
    width = y.shape[1]
    k = 0
    cls_labels = np.zeros((height, width))
    for i in range(height):
        for j in range(width):
            target = int(y[i, j])
            if target == 0:
                continue
            else:
                cls_labels[i][j] = y_pred[k]+1
                k += 1

    return cls_labels

def list_to_colormap(x_list):
    y = np.zeros((x_list.shape[0], 3))
    for index, item in enumerate(x_list):
        if item == 0:
            y[index] = np.array([0, 0, 126]) / 255
        if item == 1:
            y[index] = np.array([147, 67, 46]) / 255.
        if item == 2:
            y[index] = np.array([0, 0, 255]) / 255.
        if item == 3:
            y[index] = np.array([255, 100, 0]) / 255.
        if item == 4:
            y[index] = np.array([0, 255, 123]) / 255.
        if item == 5:
            y[index] = np.array([164, 75, 155]) / 255.
        if item == 6:
            y[index] = np.array([101, 174, 255]) / 255.
        if item == 7:
            y[index] = np.array([118, 254, 172]) / 255.
        if item == 8:
            y[index] = np.array([60, 91, 112]) / 255.
        if item == 9:
            y[index] = np.array([255, 255, 0]) / 255.
        if item == 10:
            y[index] = np.array([255, 255, 125]) / 255.
        if item == 11:
            y[index] = np.array([255, 0, 255]) / 255.
        if item == 12:
            y[index] = np.array([100, 0, 255]) / 255.
        if item == 13:
            y[index] = np.array([0, 172, 254]) / 255.
        if item == 14:
            y[index] = np.array([0, 255, 0]) / 255.
        if item == 15:
            y[index] = np.array([171, 175, 80]) / 255.
        if item == 16:
            y[index] = np.array([101, 193, 60]) / 255.

    return y

def classification_map(map, ground_truth, dpi, save_path):
    fig = plt.figure(frameon=False)
    fig.set_size_inches(ground_truth.shape[1]*2.0/dpi, ground_truth.shape[0]*2.0/dpi)

    ax = plt.Axes(fig, [0., 0., 1., 1.]) 
    ax.set_axis_off()
    ax.xaxis.set_visible(False)
    ax.yaxis.set_visible(False)
    fig.add_axes(ax)

    ax.imshow(map)
    fig.savefig(save_path, dpi=dpi)

    return 0


def test(device, net, test_loader):
    count = 0
    net.eval()
    y_pred_test = 0
    y_test = 0
    with torch.no_grad():
        for x, (inputs, labels) in enumerate(test_loader):
            inputs = inputs.to(device)
            outputs = net(inputs)

            outputs = np.argmax(outputs.detach().cpu().numpy(), axis=1)
            if count == 0:
                y_pred_test = outputs
                y_test = labels
                count = 1
            else:
                y_pred_test = np.concatenate((y_pred_test, outputs))
                y_test = np.concatenate((y_test, labels))
    return y_pred_test, y_test


def get_cls_map(net, device, all_data_loader, y, arg, model_name, test_acc):
    y_pred, y_new = test(device, net, all_data_loader)
    cls_labels = get_classification_map(y_pred, y)
    x = np.ravel(cls_labels)

    y_list = list_to_colormap(x)

    y_re = np.reshape(y_list, (y.shape[0], y.shape[1], 3))
    save_path = os.path.join('Ablation_map',
                             f"{arg.dataset}_tr1-{arg.tr_num}_{model_name}_classification-map_epoch{arg.epochs}_"
                             f"OA{test_acc}_batch_size{arg.tr_bsize}_components{arg.components}.png")
    classification_map(y_re, y, 300, save_path)
    print('------Get classification maps successful-------')


def Draw_Classification_Map_Bg(label, gt, data, name: str, scale: float = 4.0, dpi: int = 400):  # 绘制有背景的分类图
    """
    get classification map , then save to given path
    :param label: classification label, 2D
    :param name: saving path and file's name
    :param scale: scale of image. If equals to 1, then saving-size is just the label-size
    :param dpi: default is OK
    :return: null
    """
    gt_reshape = np.reshape(gt, [-1])
    height, width, bands = data.shape
    bg_idx = np.where(gt_reshape == 0, 0, 1)
    bg_idx = bg_idx.reshape((height, width))
    fig, ax = plt.subplots()
    numlabel = np.array(label)
    numlabel = numlabel * bg_idx
    v = spy.imshow(classes=numlabel.astype(np.int16), fignum=fig.number)
    ax.set_axis_off()
    ax.xaxis.set_visible(False)
    ax.yaxis.set_visible(False)
    fig.set_size_inches(label.shape[1] * scale /
                        dpi, label.shape[0] * scale / dpi)
    foo_fig = plt.gcf()  # 'get current figure'
    plt.gca().xaxis.set_major_locator(plt.NullLocator())
    plt.gca().yaxis.set_major_locator(plt.NullLocator())
    plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
    foo_fig.savefig(name + '.png', format='png',
                    transparent=True, dpi=dpi, pad_inches=0)
    plt.show()
    pass

def Draw_Classification_Map(label, name: str, scale: float = 4.0, dpi: int = 400):
    """
    get classification map , then save to given path
    :param label: classification label, 2D
    :param name: saving path and file's name
    :param scale: scale of image. If equals to 1, then saving-size is just the label-size
    :param dpi: default is OK
    :return: null
    """
    fig, ax = plt.subplots()
    numlabel = np.array(label)
    v = spy.imshow(classes=numlabel.astype(np.int16), fignum=fig.number)
    ax.set_axis_off()
    ax.xaxis.set_visible(False)
    ax.yaxis.set_visible(False)
    fig.set_size_inches(label.shape[1] * scale /
                        dpi, label.shape[0] * scale / dpi)
    foo_fig = plt.gcf()  # 'get current figure'
    plt.gca().xaxis.set_major_locator(plt.NullLocator())
    plt.gca().yaxis.set_major_locator(plt.NullLocator())
    plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
    foo_fig.savefig(name + '.png', format='png',
                    transparent=True, dpi=dpi, pad_inches=0)
    plt.show()
    pass
