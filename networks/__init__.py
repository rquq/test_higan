from networks.model import GlobalLocalAdversarialModel

all_models = {
    'gl_adversarial_model': GlobalLocalAdversarialModel,
}


def get_model(name):
    return all_models[name]