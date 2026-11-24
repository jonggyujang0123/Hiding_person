from face.networks.AdaFace import AdaFace
from face.networks.ArcFace import ArcFace


def get_model(model, backbone, **kwargs):
    """Return (face model wrapper, input image shape).

    model: 'AdaFace' (backbone e.g. 'ir_18_casia', 'ir_101_ms1mv2') or 'ArcFace'.
    """
    if model == "ArcFace":
        net = ArcFace()
    elif model == "AdaFace":
        net = AdaFace(backbone)
    else:
        raise ValueError(f"unknown face model: {model}")
    return net, (112, 112)
