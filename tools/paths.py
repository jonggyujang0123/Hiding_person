"""Output locations shared by the step scripts."""


def base_dir(dataset, method, backbone):
    """Encrypted .pt files; '_img', '_rec', '_original' siblings hold the jpgs."""
    return f'./data/face/{dataset}/{method}_{backbone}'


def attack_dir(base, n_key_data, augment, w_GAN):
    return f'{base}_attack_img_aug_{augment}_num_{n_key_data}_GAN_w_{w_GAN}'


def attack_tag(n_key_data, augment, w_GAN):
    return f'attack_num_{n_key_data}_aug_{augment}_GAN_{w_GAN}'


RESULTS_DIR = './results'


def result_json(dataset, method, backbone, tag):
    return f'{RESULTS_DIR}/{dataset}_{method}_{backbone}_{tag}.json'
