import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

INIT_SCALE = 1

def glorot(shape, dtype=torch.float32):
  # Xavier Glorot & Yoshua Bengio (AISTATS 2010) initialization (Eqn 16)
  init_range = np.sqrt(6.0 * INIT_SCALE / (shape[0] + shape[1]))
  init = torch.rand(shape, dtype=dtype) * 2 * init_range - init_range
  return nn.Parameter(init)

def zero_init(shape, dtype=torch.float32):
  init = torch.zeros(shape, dtype=dtype)
  return nn.Parameter(init)

class FNN(nn.Module):
  # hidden_layer_sizes: list of hidden layer sizes
  # out_size: Size of the last softmax layer
  def __init__(self, inp_size, hidden_layer_sizes, out_size, name, dtype=torch.float32):
    super(FNN, self).__init__()
    
    layers = []
    sizes = [inp_size] + hidden_layer_sizes + [out_size]
    for i in range(len(sizes) - 1):
      w = glorot((sizes[i], sizes[i+1]), dtype=dtype)
      b = zero_init((1, sizes[i+1]), dtype=dtype)
      layers.append([w, b])

    self.layers = nn.ParameterList([layer for layer in layers])

  # *Don't* add softmax or relu at the end
  def forward(self, inp_tensor):
    out = inp_tensor
    for idx, [w, b] in enumerate(self.layers):
      out = torch.matmul(out, w) + b
      if idx != len(self.layers) - 1:
        out = F.relu(out)

    return out

  def build(self, inp_tensor):
    return self.forward(inp_tensor)


'''
  Combines a bunch of embeddings together at a specific node
  g(sum_i(f_i)) = relu_g(Sum_i(relu_f(e_i* M_f + b_f))* M_g + b_g)
  g(sum_i(f_i)) = relu_g((Mask* (relu_f(E* M_f + b_f)))* M_g + b_g)
  To be more specific when the number of embeddings to combine is variable,
  we use a mask Ma
  Dimensions:
    E: N x d        placeholder
    M_f: d x d1     Variable
    b_f: 1 x d1     Variable
    Ma: 1 x N       placeholder
    M_g: d1 x d2    Variable
    b_g: 1 x d2     Variable
'''

class Aggregator(nn.Module):
  # N is the max number of children to be aggregated
  # d is the degree of embeddings
  # d1 is the degree of embedding transformation
  # d2 is degree of aggregation
  def __init__(self, d, d1=None, d2=None, use_mask=True, normalize_aggs=False,
                                            small_nn=False, dtype=torch.float32):
    super(Aggregator, self).__init__()
    self.d = d
    self.d1 = d1
    self.d2 = d2
    self.normalize_aggs = normalize_aggs
    self.dtype = dtype

    if d1 is None:
      d1 = self.d1 = d
    if d2 is None:
      d2 = self.d2 = d

    self.use_mask = use_mask
    if use_mask:
      self.register_buffer('Ma', None)
      
    if small_nn:
      hidden_layer_f, hidden_layer_g = [], []
    else:
      hidden_layer_f = [self.d]
      hidden_layer_g = [self.d1]

    self.f = FNN(self.d, hidden_layer_f, self.d1, 'f', dtype=dtype)
    self.g = FNN(self.d1, hidden_layer_g, self.d2, 'g', dtype=dtype)

  def build(self, E, debug=False, mask=None):
    summ = 100

    f = F.relu(self.f.build(E))
    self.f_out = f

    if debug:
      print('output of f: ', f)

    if self.use_mask or mask is not None:
      if mask is None:
        mask = self.Ma

      g = torch.matmul(mask, f)
      if self.normalize_aggs:
        d = torch.sum(mask) if torch.sum(mask) > 0 else 1.0
        g /= d

      if debug:
        print(f, g, self.Ma)
    else:
      g = torch.sum(f, 0, keepdim=True)

    if debug:
      print('after mask: ', g)

    g = F.relu(self.g.build(g))

    if debug:
      print('output of g: ', g)

    return g

  def get_ph(self):
    return self.Ma

class Classifier(nn.Module):
  def __init__(self, inp_size, hidden_layer_sizes, out_size, dtype=torch.float32):
    super(Classifier, self).__init__()
    self.nn = FNN(inp_size, hidden_layer_sizes,
                   out_size, 'classifier', dtype=dtype)

  def build(self, inp_tensor):
    return self.nn.build(inp_tensor)

''' 
  change this to be generic across different graphs to be placed
'''
class Messenger(nn.Module):

  def __init__(self, d, d1, small_nn=False, dtype=torch.float32):
    super(Messenger, self).__init__()
    # forward pass
    self.fpa = Aggregator(d, d1, d1, False, small_nn=small_nn, dtype=dtype)
    self.bpa = Aggregator(d, d1, d1, False, small_nn=small_nn, dtype=dtype)
    if small_nn:
      self.node_transform = FNN(d, [d], d1, 'fnn', dtype=dtype)
    else:
      self.node_transform = FNN(d, [d, d], d1, 'fnn', dtype=dtype)

  def build(self, G, node_order, E, bs=1):
    try:
      self_trans = self.node_transform.build(E)
      def message_pass(nodes, messages_from, agg):
        node2emb = {}

        for n in nodes:
          msgs = [node2emb[pred] for pred in messages_from(n)]

          node2emb[n] = torch.unsqueeze(self_trans[G.get_idx(n), :], dim=0)

          if len(msgs) > 0:
            t = torch.cat(msgs, dim=0)
            inp = agg.build(t)
            node2emb[n] += inp

        return torch.cat([node2emb[n] for n in G.nodes()], dim=0)

      out_fpa = message_pass(node_order, G.predecessors, self.fpa)
      out_bpa = message_pass(reversed(node_order), G.neighbors, self.bpa)

      out = torch.cat([out_fpa, out_bpa], dim=-1)
      
      return out
    except Exception:
      import my_utils; my_utils.PrintException()
      import pdb; pdb.set_trace()

class RadialMessenger(Messenger):

  def __init__(self, k, d, d1, small_nn=False, dtype=torch.float32):
    super(RadialMessenger, self).__init__(d, d1, small_nn, dtype)
    self.dtype = dtype
    self.k = k

  def build(self, G, f_adj, b_adj, E, bs=1):
    assert np.trace(f_adj) == 0
    assert np.trace(b_adj) == 0

    E = E.to(dtype=self.dtype)

    E = E.reshape(-1, E.shape[-1])
    self_trans = self.node_transform.build(E)

    def message_pass(adj, agg):
        sink_mask = (torch.sum(adj, dim=-1) > 0)
        sink_mask = sink_mask.to(dtype=self.dtype)
        adj = adj.to(dtype=self.dtype)

        x = self_trans
        for i in range(self.k):
          x = agg.build(x, mask=adj)
          x = sink_mask * x.transpose(0, 1)
          x = x.transpose(0, 1)
          x += self_trans

        return x

    def f(adj):
      n = adj.shape[0]
      t = torch.zeros([bs*n, bs*n], dtype=torch.float32)
      for i in range(bs):
        t[i*n: (i+1)* n, i*n: (i+1)*n] = torch.tensor(adj, dtype=torch.float32)

      return t

    f_adj = f(f_adj)
    b_adj = f(b_adj)

    out_fpa = message_pass(f_adj, self.fpa)
    out_bpa = message_pass(b_adj, self.bpa)

    out = torch.cat([out_fpa, out_bpa], dim=-1)
    out = out.to(torch.float32)

    return out

  def mess_build(self, G, node_order, E):
    return super().build(G, node_order, E)


