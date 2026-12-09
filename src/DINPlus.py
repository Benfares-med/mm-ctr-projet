"""
Tache 2 (MM-CTR) : DINPlus, une variante du DIN fourni (un seul reseau, entraine de bout en bout).

Differences avec src/DIN.py :
  1. dropout sur les embeddings d'items (parametre emb_dropout) -> limite le sur-apprentissage
  2. interactions terme a terme : target * attention_pooling et target * mean_pooling
  3. resume moyen (non pondere) de l'historique

Les embeddings d'entree restent ceux fournis. Aucun ensemble, aucun arbre, aucun pre-entrainement.
"""
import torch
from torch import nn
from fuxictr.pytorch.layers import MLP_Block
from .DIN import DIN


class DINPlus(DIN):
    def __init__(self, feature_map, **kwargs):
        emb_dropout = kwargs.pop("emb_dropout", 0.1)
        super(DINPlus, self).__init__(feature_map, **kwargs)
        self.emb_drop = nn.Dropout(emb_dropout)
        # la tete MLP recoit 2 blocs de plus (target*pooling, target*mean) et un resume moyen en moins
        # DIN : sum_emb_out_dim + item_info_dim ; ici 4 blocs d'item (target, att, target*att, target*mean)
        input_dim = feature_map.sum_emb_out_dim() + 3 * self.item_info_dim
        dnn_activations = kwargs.get("dnn_activations", "ReLU")
        self.dnn = MLP_Block(input_dim=input_dim,
                             output_dim=1,
                             hidden_units=kwargs.get("dnn_hidden_units", [512, 128, 64]),
                             hidden_activations=dnn_activations,
                             output_activation=self.output_activation,
                             dropout_rates=kwargs.get("net_dropout", 0),
                             batch_norm=kwargs.get("batch_norm", False))
        # la tete a change : on refait l'optimiseur, l'initialisation et le placement sur le GPU
        self.compile(kwargs["optimizer"], kwargs["loss"], kwargs.get("learning_rate", 1e-3))
        self.reset_parameters()
        self.model_to_device()

    def forward(self, inputs):
        batch_dict, item_dict, mask = self.get_inputs(inputs)
        emb_list = []
        if batch_dict:
            emb_list.append(self.embedding_layer(batch_dict, flatten_emb=True))
        item_feat_emb = self.embedding_layer(item_dict, flatten_emb=True)
        batch_size = mask.shape[0]
        item_feat_emb = item_feat_emb.view(batch_size, -1, self.item_info_dim)
        item_feat_emb = self.emb_drop(item_feat_emb)
        target_emb = item_feat_emb[:, -1, :]
        sequence_emb = item_feat_emb[:, 0:-1, :]
        att_emb = self.attention_layers(target_emb, sequence_emb, mask)
        m = mask.unsqueeze(-1)
        mean_emb = (sequence_emb * m).sum(1) / m.sum(1).clamp(min=1.0)
        emb_list += [target_emb, att_emb, target_emb * att_emb, target_emb * mean_emb]
        feature_emb = torch.cat(emb_list, dim=-1)
        y_pred = self.dnn(feature_emb)
        return {"y_pred": y_pred}
