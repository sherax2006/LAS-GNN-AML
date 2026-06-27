import torch.nn as nn
from torch_geometric.nn import GINEConv, BatchNorm, Linear, GATConv, PNAConv, RGCNConv
import torch.nn.functional as F
import torch
import logging


class SignedAddConv(nn.Module):
    """
    First LAS-GNN layer: signed message passing with ADD (sum) aggregation.

    For each node v, collects all neighbours (both incoming u->v and outgoing v->u)
    and computes d_{u,v} = Linear(+1) for incoming, Linear(-1) for outgoing,
    then aggregates d_{u,v} ⊙ h_u via scatter-sum.
    """
    def __init__(self, in_channels: int):
        super().__init__()
        # Maps scalar ±1 to a learned vector of size in_channels (no bias so Linear(-x) = -Linear(x))
        self.dir_linear = nn.Linear(1, in_channels, bias=False)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        device = x.device
        num_nodes, H = x.size()
        src, dst = edge_index  # directed edges src -> dst

        # Incoming messages (src -> dst): target node = dst, neighbour = src, sign = +1
        # Outgoing messages (src -> dst): target node = src, neighbour = dst, sign = -1
        all_target   = torch.cat([dst, src], dim=0)          # (2E,)
        all_neighbor = torch.cat([src, dst], dim=0)          # (2E,)
        all_sign     = torch.cat([
            torch.ones (dst.size(0), 1, device=device),
            -torch.ones(src.size(0), 1, device=device),
        ], dim=0)                                            # (2E, 1)

        dir_vecs = self.dir_linear(all_sign)                 # (2E, H)
        messages = dir_vecs * x[all_neighbor]                # (2E, H)  element-wise product

        agg = torch.zeros(num_nodes, H, device=device)
        agg.scatter_add_(0, all_target.unsqueeze(1).expand_as(messages), messages)
        return agg


class SignedLSTMConv(nn.Module):
    """
    LAS-GNN layer: signed message passing with LSTM aggregation sorted by timestamp.

    Neighbours (incoming + outgoing) are sorted in ascending timestamp order for each
    target node and processed through a single-layer LSTM. The final hidden state is
    used as the aggregated representation.

    max_seq_len caps the number of neighbours fed to the LSTM per node. When a node
    has more neighbours than this limit, only the most recent max_seq_len transactions
    are kept (the tail of the time-sorted sequence). This prevents OOM on hub nodes
    that appear in many sampled subgraphs simultaneously.
    """
    def __init__(self, in_channels: int, out_channels: int, max_seq_len: int = 100):
        super().__init__()
        self.dir_linear   = nn.Linear(1, in_channels, bias=False)
        self.lstm         = nn.LSTM(in_channels, out_channels, batch_first=True)
        self.out_channels = out_channels
        self.max_seq_len  = max_seq_len

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_timestamps: torch.Tensor) -> torch.Tensor:
        device = x.device
        num_nodes, H = x.size()
        src, dst = edge_index

        all_target   = torch.cat([dst, src], dim=0)
        all_neighbor = torch.cat([src, dst], dim=0)
        all_ts       = torch.cat([edge_timestamps, edge_timestamps], dim=0)
        all_sign     = torch.cat([
            torch.ones (dst.size(0), 1, device=device),
            -torch.ones(src.size(0), 1, device=device),
        ], dim=0)

        dir_vecs = self.dir_linear(all_sign)                 # (2E, H)
        messages = dir_vecs * x[all_neighbor]                # (2E, H)

        # Two-step stable sort → lexicographic order by (target_node, timestamp)
        ts_sort_idx     = all_ts.argsort(stable=True)
        target_sort_idx = all_target[ts_sort_idx].argsort(stable=True)
        sort_idx        = ts_sort_idx[target_sort_idx]

        sorted_target   = all_target[sort_idx]
        sorted_messages = messages[sort_idx]

        # Group consecutive messages by target node (same targets are now adjacent)
        unique_targets, counts = torch.unique_consecutive(sorted_target, return_counts=True)

        sequences = list(torch.split(sorted_messages, counts.tolist()))

        # Truncate to the most recent max_seq_len transactions per node to avoid
        # OOM on high-degree hub nodes (keeps the temporally most relevant context)
        if self.max_seq_len is not None:
            sequences = [s[-self.max_seq_len:] for s in sequences]

        packed = torch.nn.utils.rnn.pack_sequence(sequences, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        lstm_out = h_n.squeeze(0)                            # (unique_targets, out_channels)

        agg = torch.zeros(num_nodes, self.out_channels, device=device)
        agg[unique_targets] = lstm_out
        return agg


class LASGNN(nn.Module):
    """
    LAS-GNN: LSTM-based Aggregation and Signed message passing GNN.

    Architecture (per LAS-GNN paper, Section 3.2):
    - Layer 1   : signed message passing + ADD aggregation (no temporal ordering)
    - Layers 2-K: signed message passing + LSTM aggregation sorted by timestamp
    - Each layer: h^(k) = Mean(h^(k-1), ReLU(BN(a^(k))))
    - Output    : edge-level classification via MLP on [h_src, h_dst, edge_emb]
    """
    def __init__(self, num_features: int, num_gnn_layers: int, n_classes: int = 2,
                 n_hidden: int = 64, edge_dim: int = None,
                 dropout: float = 0.0, final_dropout: float = 0.5,
                 max_seq_len: int = 100):
        super().__init__()
        self.n_hidden       = n_hidden
        self.num_gnn_layers = max(num_gnn_layers, 1)
        self.final_dropout  = final_dropout

        self.node_emb = nn.Linear(num_features, n_hidden)
        self.edge_emb = nn.Linear(edge_dim, n_hidden)

        # Layer 1: ADD with signed message passing
        self.first_conv = SignedAddConv(n_hidden)
        self.first_bn   = BatchNorm(n_hidden)

        # Layers 2..K: LSTM with signed message passing
        n_lstm = self.num_gnn_layers - 1
        self.lstm_convs = nn.ModuleList([SignedLSTMConv(n_hidden, n_hidden, max_seq_len) for _ in range(n_lstm)])
        self.lstm_bns   = nn.ModuleList([BatchNorm(n_hidden)                             for _ in range(n_lstm)])

        self.mlp = nn.Sequential(
            nn.Linear(n_hidden * 3, 50), nn.ReLU(), nn.Dropout(final_dropout),
            nn.Linear(50, 25),           nn.ReLU(), nn.Dropout(final_dropout),
            nn.Linear(25, n_classes),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index
        # edge_attr[:, 0] is the (normalised) timestamp after the unique-ID column is stripped
        timestamps = edge_attr[:, 0]

        x            = self.node_emb(x)
        edge_attr_emb = self.edge_emb(edge_attr)

        # Layer 1: ADD + signed MP → h^(1) = Mean(h^(0), ReLU(BN(a^(1))))
        a = self.first_conv(x, edge_index)
        x = (x + F.relu(self.first_bn(a))) / 2

        # Layers 2..K: LSTM + signed MP
        for lstm_conv, bn in zip(self.lstm_convs, self.lstm_bns):
            a = lstm_conv(x, edge_index, timestamps)
            x = (x + F.relu(bn(a))) / 2

        # Edge-level classification: concatenate [h_src, h_dst, edge_emb]
        x = x[edge_index.T].reshape(-1, 2 * self.n_hidden).relu()
        x = torch.cat([x, edge_attr_emb], dim=1)
        return self.mlp(x)

class GINe(torch.nn.Module):
    def __init__(self, num_features, num_gnn_layers, n_classes=2, 
                n_hidden=100, edge_updates=False, residual=True, 
                edge_dim=None, dropout=0.0, final_dropout=0.5):
        super().__init__()
        self.n_hidden = n_hidden
        self.num_gnn_layers = num_gnn_layers
        self.edge_updates = edge_updates
        self.final_dropout = final_dropout

        self.node_emb = nn.Linear(num_features, n_hidden)
        self.edge_emb = nn.Linear(edge_dim, n_hidden)

        self.convs = nn.ModuleList()
        self.emlps = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        for _ in range(self.num_gnn_layers):
            conv = GINEConv(nn.Sequential(
                nn.Linear(self.n_hidden, self.n_hidden), 
                nn.ReLU(), 
                nn.Linear(self.n_hidden, self.n_hidden)
                ), edge_dim=self.n_hidden)
            if self.edge_updates: self.emlps.append(nn.Sequential(
                nn.Linear(3 * self.n_hidden, self.n_hidden),
                nn.ReLU(),
                nn.Linear(self.n_hidden, self.n_hidden),
            ))
            self.convs.append(conv)
            self.batch_norms.append(BatchNorm(n_hidden))

        self.mlp = nn.Sequential(Linear(n_hidden*3, 50), nn.ReLU(), nn.Dropout(self.final_dropout),Linear(50, 25), nn.ReLU(), nn.Dropout(self.final_dropout),
                              Linear(25, n_classes))

    def forward(self, x, edge_index, edge_attr):
        src, dst = edge_index

        x = self.node_emb(x)
        edge_attr = self.edge_emb(edge_attr)

        for i in range(self.num_gnn_layers):
            x = (x + F.relu(self.batch_norms[i](self.convs[i](x, edge_index, edge_attr)))) / 2
            if self.edge_updates: 
                edge_attr = edge_attr + self.emlps[i](torch.cat([x[src], x[dst], edge_attr], dim=-1)) / 2

        x = x[edge_index.T].reshape(-1, 2 * self.n_hidden).relu()
        x = torch.cat((x, edge_attr.view(-1, edge_attr.shape[1])), 1)
        out = x
        
        return self.mlp(out)    
    
class GATe(torch.nn.Module):
    def __init__(self, num_features, num_gnn_layers, n_classes=2, n_hidden=100, n_heads=4, edge_updates=False, edge_dim=None, dropout=0.0, final_dropout=0.5):
        super().__init__()
        # GAT specific code
        tmp_out = n_hidden // n_heads
        n_hidden = tmp_out * n_heads

        self.n_hidden = n_hidden
        self.n_heads = n_heads
        self.num_gnn_layers = num_gnn_layers
        self.edge_updates = edge_updates
        self.dropout = dropout
        self.final_dropout = final_dropout
        
        self.node_emb = nn.Linear(num_features, n_hidden)
        self.edge_emb = nn.Linear(edge_dim, n_hidden)
        
        self.convs = nn.ModuleList()
        self.emlps = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for _ in range(self.num_gnn_layers):
            conv = GATConv(self.n_hidden, tmp_out, self.n_heads, concat = True, dropout = self.dropout, add_self_loops = True, edge_dim=self.n_hidden)
            if self.edge_updates: self.emlps.append(nn.Sequential(nn.Linear(3 * self.n_hidden, self.n_hidden),nn.ReLU(),nn.Linear(self.n_hidden, self.n_hidden),))
            self.convs.append(conv)
            self.batch_norms.append(BatchNorm(n_hidden))
                
        self.mlp = nn.Sequential(Linear(n_hidden*3, 50), nn.ReLU(), nn.Dropout(self.final_dropout),Linear(50, 25), nn.ReLU(), nn.Dropout(self.final_dropout),Linear(25, n_classes))
            
    def forward(self, x, edge_index, edge_attr):
        src, dst = edge_index
        
        x = self.node_emb(x)
        edge_attr = self.edge_emb(edge_attr)
        
        for i in range(self.num_gnn_layers):
            x = (x + F.relu(self.batch_norms[i](self.convs[i](x, edge_index, edge_attr)))) / 2
            if self.edge_updates:
                edge_attr = edge_attr + self.emlps[i](torch.cat([x[src], x[dst], edge_attr], dim=-1)) / 2
                    
        logging.debug(f"x.shape = {x.shape}, x[edge_index.T].shape = {x[edge_index.T].shape}")
        x = x[edge_index.T].reshape(-1, 2 * self.n_hidden).relu()
        logging.debug(f"x.shape = {x.shape}")
        x = torch.cat((x, edge_attr.view(-1, edge_attr.shape[1])), 1)
        logging.debug(f"x.shape = {x.shape}")
        out = x

        return self.mlp(out)
    
class PNA(torch.nn.Module):
    def __init__(self, num_features, num_gnn_layers, n_classes=2, 
                n_hidden=100, edge_updates=True,
                edge_dim=None, dropout=0.0, final_dropout=0.5, deg=None):
        super().__init__()
        n_hidden = int((n_hidden // 5) * 5)
        self.n_hidden = n_hidden
        self.num_gnn_layers = num_gnn_layers
        self.edge_updates = edge_updates
        self.final_dropout = final_dropout

        aggregators = ['mean', 'min', 'max', 'std']
        scalers = ['identity', 'amplification', 'attenuation']

        self.node_emb = nn.Linear(num_features, n_hidden)
        self.edge_emb = nn.Linear(edge_dim, n_hidden)

        self.convs = nn.ModuleList()
        self.emlps = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        for _ in range(self.num_gnn_layers):
            conv = PNAConv(in_channels=n_hidden, out_channels=n_hidden,
                           aggregators=aggregators, scalers=scalers, deg=deg,
                           edge_dim=n_hidden, towers=5, pre_layers=1, post_layers=1,
                           divide_input=False)
            if self.edge_updates: self.emlps.append(nn.Sequential(
                nn.Linear(3 * self.n_hidden, self.n_hidden),
                nn.ReLU(),
                nn.Linear(self.n_hidden, self.n_hidden),
            ))
            self.convs.append(conv)
            self.batch_norms.append(BatchNorm(n_hidden))

        self.mlp = nn.Sequential(Linear(n_hidden*3, 50), nn.ReLU(), nn.Dropout(self.final_dropout),Linear(50, 25), nn.ReLU(), nn.Dropout(self.final_dropout),
                              Linear(25, n_classes))

    def forward(self, x, edge_index, edge_attr):
        src, dst = edge_index

        x = self.node_emb(x)
        edge_attr = self.edge_emb(edge_attr)

        for i in range(self.num_gnn_layers):
            x = (x + F.relu(self.batch_norms[i](self.convs[i](x, edge_index, edge_attr)))) / 2
            if self.edge_updates: 
                edge_attr = edge_attr + self.emlps[i](torch.cat([x[src], x[dst], edge_attr], dim=-1)) / 2

        logging.debug(f"x.shape = {x.shape}, x[edge_index.T].shape = {x[edge_index.T].shape}")
        x = x[edge_index.T].reshape(-1, 2 * self.n_hidden).relu()
        logging.debug(f"x.shape = {x.shape}")
        x = torch.cat((x, edge_attr.view(-1, edge_attr.shape[1])), 1)
        logging.debug(f"x.shape = {x.shape}")
        out = x
        return self.mlp(out)
    
class RGCN(nn.Module):
    def __init__(self, num_features, edge_dim, num_relations, num_gnn_layers, n_classes=2, 
                n_hidden=100, edge_update=False,
                residual=True,
                dropout=0.0, final_dropout=0.5, n_bases=-1):
        super(RGCN, self).__init__()

        self.num_features = num_features
        self.num_gnn_layers = num_gnn_layers
        self.n_hidden = n_hidden
        self.residual = residual
        self.dropout = dropout
        self.final_dropout = final_dropout
        self.n_classes = n_classes
        self.edge_update = edge_update
        self.num_relations = num_relations
        self.n_bases = n_bases

        self.node_emb = nn.Linear(num_features, n_hidden)
        self.edge_emb = nn.Linear(edge_dim, n_hidden)

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.mlp = nn.ModuleList()

        if self.edge_update:
            self.emlps = nn.ModuleList()
            self.emlps.append(nn.Sequential(
                nn.Linear(3 * self.n_hidden, self.n_hidden),
                nn.ReLU(),
                nn.Linear(self.n_hidden, self.n_hidden),
            ))
        
        for _ in range(self.num_gnn_layers):
            conv = RGCNConv(self.n_hidden, self.n_hidden, num_relations, num_bases=self.n_bases)
            self.convs.append(conv)
            self.bns.append(nn.BatchNorm1d(self.n_hidden))

            if self.edge_update:
                self.emlps.append(nn.Sequential(
                    nn.Linear(3 * self.n_hidden, self.n_hidden),
                    nn.ReLU(),
                    nn.Linear(self.n_hidden, self.n_hidden),
                ))

        self.mlp = nn.Sequential(Linear(n_hidden*3, 50), nn.ReLU(), nn.Dropout(self.final_dropout), Linear(50, 25), nn.ReLU(), nn.Dropout(self.final_dropout),
                              Linear(25, n_classes))

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                m.reset_parameters()
            elif isinstance(m, RGCNConv):
                m.reset_parameters()
            elif isinstance(m, nn.BatchNorm1d):
                m.reset_parameters()

    def forward(self, x, edge_index, edge_attr):
        edge_type = edge_attr[:, -1].long()
        #edge_attr = edge_attr[:, :-1]
        src, dst = edge_index

        x = self.node_emb(x)
        edge_attr = self.edge_emb(edge_attr)

        for i in range(self.num_gnn_layers):
            x =  (x + F.relu(self.bns[i](self.convs[i](x, edge_index, edge_type)))) / 2
            if self.edge_update:
                edge_attr = (edge_attr + F.relu(self.emlps[i](torch.cat([x[src], x[dst], edge_attr], dim=-1)))) / 2
        
        x = x[edge_index.T].reshape(-1, 2 * self.n_hidden).relu()
        x = torch.cat((x, edge_attr.view(-1, edge_attr.shape[1])), 1)
        x = self.mlp(x)
        out = x

        return x