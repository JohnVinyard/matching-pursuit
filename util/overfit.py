from os import PathLike
from typing import Callable, Iterable, List, Tuple

from torch import nn
import torch

from data import get_one_audio_segment
from .device import device
from modules import max_norm
from .playable import encode_audio
from torch.optim import Adam, Optimizer
import conjure
from conjure import serve_conjure
from conjure.storage import Collection
from itertools import count


LossFunc = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

LoggerFactory = Callable[[conjure.LmdbCollection], List[conjure.Conjure]]

TrainingLoopHook = Callable[[int, List[conjure.Conjure], nn.Module, Optimizer, torch.Tensor], None]

ModelEval = Callable[[nn.Module], Tuple[torch.Tensor, torch.Tensor]]

def default_model_eval(model: nn.Module, loss_func: LossFunc, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    recon = model.forward()
    loss = loss_func(recon, target)
    return recon, loss


def default_training_loop_hook(
        iteration: int,
        loggers: List[conjure.Conjure],
        model: nn.Module,
        optim: Optimizer,
        target: torch.Tensor):

    pass

def add_loggers(collection: conjure.LmdbCollection) -> List[conjure.Conjure]:
    return []

def overfit_model(
        n_samples: int,
        model: nn.Module,
        loss_func: LossFunc,
        collection_name: PathLike = None,
        learning_rate: float = 1e-3,
        logger_factory: LoggerFactory = add_loggers,
        training_loop_hook: TrainingLoopHook = default_training_loop_hook,
        model_eval: ModelEval = default_model_eval,
        device=device,
        web_components_version='0.0.101',
        port: int = 9999,
        collection: Collection = None,
        param_groups: Iterable[dict] = None):
    """
    Results are logged to `collection`, or, if it's not given, to an
    LmdbCollection at `collection_name`.

    param_groups: Adam's parameter groups, for learning rates that differ
    within the model; `learning_rate` applies to any group without its own
    `lr`.  All of the model's parameters, in one group, if not given.
    """
    if collection is None and collection_name is None:
        raise ValueError('one of collection or collection_name is required')

    target = get_one_audio_segment(n_samples).to(device)

    model = model.to(device)
    optimizer = Adam(model.parameters() if param_groups is None else param_groups, lr=learning_rate)
    if collection is None:
        collection = conjure.LmdbCollection(path=collection_name)

    t, r = conjure.loggers(
        ['target', 'recon', ],
        'audio/wav',
        encode_audio,
        collection)

    other_loggers = logger_factory(collection)

    serve_conjure(
        [t, r, *other_loggers],
        port=port,
        n_workers=1,
        web_components_version=web_components_version)

    t(max_norm(target))

    for i in count():
        optimizer.zero_grad()
        
        # recon = model.forward()
        # loss = loss_func(recon, target)
        
        recon, loss = model_eval(model, loss_func, target)

        r(max_norm(recon))
        
        loss.backward()
        optimizer.step()
        training_loop_hook(i, other_loggers, model, optimizer, target)
        print(i, loss.item())
