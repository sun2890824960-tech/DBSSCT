import os
import scipy.io as sio
from sklearn.decomposition import PCA
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler


def loadData(name, num_components=None):
    data_path = os.path.join(os.getcwd(), 'data')
    if name == 'IP':
        data = sio.loadmat(os.path.join(data_path, 'Indian_pines_corrected.mat'))['indian_pines_corrected']
        labels = sio.loadmat(os.path.join(data_path, 'Indian_pines_gt.mat'))['indian_pines_gt']
    elif name == 'PU':
        data = sio.loadmat(os.path.join(data_path, 'PaviaU.mat'))['paviaU']
        labels = sio.loadmat(os.path.join(data_path, 'PaviaU_gt.mat'))['paviaU_gt']
    elif name == 'Houston13':
        data = sio.loadmat(os.path.join(data_path, 'Houston13.mat'))['Houston']
        labels = sio.loadmat(os.path.join(data_path, 'Houston13_gt.mat'))['Houston_gt']
    elif name == 'Botswana':
        data = sio.loadmat(os.path.join(data_path, 'Botswana.mat'))['Botswana']
        labels = sio.loadmat(os.path.join(data_path, 'Botswana_gt.mat'))['Botswana_gt']
    elif name == 'KSC':
        data = sio.loadmat(os.path.join(data_path, 'KSC_corrected.mat'))['KSC']
        labels = sio.loadmat(os.path.join(data_path, 'KSC_gt.mat'))['KSC_gt']
    elif name == 'Salinas':
        data = sio.loadmat(os.path.join(data_path, 'Salinas_corrected.mat'))['salinas_corrected']
        labels = sio.loadmat(os.path.join(data_path, 'Salinas_gt.mat'))['salinas_gt']
    elif name == 'PC':
        data = sio.loadmat(os.path.join(data_path, 'Pavia.mat'))['Pavia']
        labels = sio.loadmat(os.path.join(data_path, 'Pavia_gt.mat'))['Pavia_gt']
    elif name == 'LOK':
        data = sio.loadmat(os.path.join(data_path, 'Loukia.mat'))['ori_data']
        labels = sio.loadmat(os.path.join(data_path, 'Loukia_gt.mat'))['map']
    elif name == 'WHU_Han':
        data = sio.loadmat(os.path.join(data_path, 'WHU_Hi_HanChuan.mat'))['WHU_Hi_HanChuan']
        labels = sio.loadmat(os.path.join(data_path, 'WHU_Hi_HanChuan_gt.mat'))['WHU_Hi_HanChuan_gt']
    elif name == 'WHU_Hong':
        data = sio.loadmat(os.path.join(data_path, 'WHU_Hi_HongHu.mat'))['WHU_Hi_HongHu']
        labels = sio.loadmat(os.path.join(data_path, 'WHU_Hi_HongHu_gt.mat'))['WHU_Hi_HongHu_gt']
    elif name == 'WHU_Hi_Long':
        data = sio.loadmat(os.path.join(data_path, 'WHU_Hi_LongKou.mat'))['WHU_Hi_LongKou']
        labels = sio.loadmat(os.path.join(data_path, 'WHU_Hi_LongKou_gt.mat'))['WHU_Hi_LongKou_gt']
    elif name == 'tea':
        data = sio.loadmat(os.path.join(data_path, 'tea.mat'))['tea']
        labels = sio.loadmat(os.path.join(data_path, 'tea_gt.mat'))['tea_gt']
    elif name == 'xuzhou':
        data = sio.loadmat(os.path.join(data_path, 'xuzhou.mat'))['xuzhou']
        labels = sio.loadmat(os.path.join(data_path, 'xuzhou_gt.mat'))['xuzhou_gt']
    else:
        print("NO DATASET")
        exit()

    shapeor = data.shape
    data = data.reshape(-1, data.shape[-1])
    if num_components is not None:
        data = PCA(n_components=num_components).fit_transform(data)
        shapeor = np.array(shapeor)
        shapeor[-1] = num_components
    data = StandardScaler().fit_transform(data)
    data = data.reshape(shapeor)
    num_classes = len(np.unique(labels)) - 1
    return data, labels, num_classes


class HISDataset(Dataset):
    def __init__(self, dataset, flip_enhance=False, radiation_enhance=False, mixture_enhance=False):
        super(HISDataset, self).__init__()
        self.data = dataset[0].astype(np.float32)
        self.labels = []
        for n in dataset[1]:
            self.labels += [int(n)]
        self.flip_enhance = flip_enhance
        self.radiation_enhance = radiation_enhance
        self.mixture_enhance = mixture_enhance

    def __getitem__(self, index):
        img = np.asarray(self.data[index, :, :, :])
        label = self.labels[index]

        if self.flip_enhance:
            img = self.random_flip(img)
        if self.radiation_enhance:
            img = self.radiation_noise(img)
        if self.mixture_enhance:
            img = self.mixture_noise(img)

        img = img.astype(np.float32)

        img = torch.from_numpy(img)

        return img, label

    def __len__(self):
        return len(self.labels)

    def __labels__(self):
        return self.labels

    @staticmethod
    def random_flip(img):
        do_augment = np.random.random()
        if do_augment > 0.5:
            prob = np.random.random()
            if 0 <= prob <= 0.2:
                img = np.fliplr(img)
            elif 0.2 < prob <= 0.4:
                img = np.flipud(img)
        return img

    @staticmethod
    def radiation_noise(img, alpha_range=(0.9, 1.1), beta=1 / 25):
        alpha = np.random.uniform(alpha_range[0], alpha_range[1])  # 乘性噪声
        noise = np.random.normal(0, beta, img.shape)  # 加性噪声
        img = img * alpha + noise
        return img

    @staticmethod
    def mixture_noise(img, noise_level=0.1):
        noise = np.random.uniform(-noise_level, noise_level, img.shape)
        img = img + noise
        return img


class HyperDataset(Dataset):
    def __init__(self, dataset, transfor):
        super(HyperDataset, self).__init__()
        self.data = dataset[0].astype(np.float32)
        self.transformer = transfor
        self.labels = []
        for n in dataset[1]:
            self.labels += [int(n)]

    def __getitem__(self, index):
        img = torch.from_numpy(np.asarray(self.data[index, :, :, :]))
        label = self.labels[index]
        return img, label

    def __len__(self):
        return len(self.labels)

    def __labels__(self):
        return self.labels
