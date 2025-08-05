import numpy as np
import torch
import torch.nn as nn
from rl_agent import *
from nn_primitives import *
from progressive_nn import *


class MessagePassingProgressiveNN(ProgressiveNN):

  def __init__(self,
               emb_size,
               n_nodes,
               n_devs,
               pg,
               config,
               mp=False,
               debug=False,
               seed=42,
               normalize_aggs=False,
               bn_pre_classifier=False,
               small_nn=False,
               no_msg_passing=False,
               radial_mp=None,
               bs=1,
               dtype=torch.float32):

    super(MessagePassingProgressiveNN, self).__init__(seed, config['dont_repeat_ff'], bs)

    self.tri_agg = config['tri_agg']
    self.E = None  # Will be set during forward pass

    d_msg = emb_size

    if not no_msg_passing:
      if radial_mp is not None:
        self.mess = RadialMessenger(radial_mp,
                                    emb_size,
                                    d_msg,
                                    small_nn=small_nn,
                                    dtype=dtype)
      else:
        self.mess = Messenger(emb_size, d_msg, small_nn=small_nn)
        assert pg.nodes() == pg.topo_order()

      d_agg = 2 * d_msg
    else:
      d_agg = d_msg

    if self.tri_agg:
      args = [d_agg, d_agg, d_agg, True, normalize_aggs, small_nn]
      self.agg_p = Aggregator(*args)
      self.agg_c = Aggregator(*args)
      self.agg_r = Aggregator(*args)
      self.register_buffer('self_mask', None)

    elif config['agg_msgs']:
      # aggregate back and forward message embeddings
      self.agg = Aggregator(d_agg, d_agg, d_agg, False, normalize_aggs,
                            small_nn)

    # convert to 1x N shape before feed-forward
    if small_nn:
      classifier_hidden_layers = [None]  # Will be set during forward pass
    else:
      classifier_hidden_layers = [None, None]  # Will be set during forward pass

    self.classifier = Classifier(None, classifier_hidden_layers, n_devs)
    self.bn_pre_classifier = bn_pre_classifier
    if bn_pre_classifier:
      self.batch_norm = nn.BatchNorm1d(None)  # Will be set during forward pass

  def forward(self, E, pg, bs=1):
    self.E = E
    d_msg = E.shape[-1]

    if hasattr(self, 'mess'):
      if hasattr(self.mess, 'k'):  # RadialMessenger
        out = self.mess.build(pg, pg.get_fadj(), pg.get_badj(), E, bs=bs)
      else:  # Messenger
        out = self.mess.build(pg, pg.nodes(), E, bs=bs)
      d_agg = 2 * d_msg
      self.mp_out = out
    else:
      out = E.reshape(-1, E.shape[-1])
      d_agg = d_msg

    if self.tri_agg:
      agg_p_out = self.agg_p.build(out)
      agg_c_out = self.agg_c.build(out)
      agg_r_out = self.agg_r.build(out)

      self_out = torch.matmul(self.self_mask, out)

      self.agg_p_out, self.agg_c_out, self.agg_r_out = agg_p_out, agg_c_out, agg_r_out
      self.self_out = self_out
      out = torch.cat([agg_p_out, agg_c_out, agg_r_out, self_out], dim=-1)
      self.triagg_out = out

    elif hasattr(self, 'agg'):
      # aggregate back and forward message embeddings
      out = self.agg.build(out)

    # convert to 1x N shape before feed-forward
    out = out.reshape(bs, -1)
    inp_size = out.shape[-1]

    if self.bn_pre_classifier:
      out = self.batch_norm(out)

    if inp_size != self.classifier.nn.layers[0][0].shape[0]:
      # Update classifier input size if needed
      self.classifier = Classifier(inp_size, [2 * inp_size, inp_size] if not hasattr(self, 'small_nn') else [inp_size], self.classifier.nn.layers[-1][1].shape[1])

    logits = self.classifier.build(out)

    if hasattr(self, 'tanhc_decay_func') and self.tanhc_decay_func is not None:
      logits = torch.tanh(logits) * self.tanhc_decay_func

    return logits
