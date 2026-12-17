import numpy as np
import torch


def load_all_representations(filepath):
    graphs = []
    with open(filepath, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    num_graphs = int(lines[0])
    idx = 1

    for _ in range(num_graphs):
        num_nodes, graph_label = map(int, lines[idx].split())
        idx += 1

        src, dst = [], []
        node_labels = []
        adj_matrix = np.zeros((num_nodes, num_nodes), dtype=int)

        for u in range(num_nodes):
            parts = list(map(int, lines[idx].split()))
            idx += 1

            n_label = parts[0]
            degree = parts[1]
            neighbors = parts[2 : 2 + degree]

            node_labels.append(n_label)
            for v in neighbors:
                src.append(u)
                dst.append(v)
                adj_matrix[u, v] = 1

        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_list = list(zip(src, dst))

        graphs.append({
            "label": graph_label,
            "node_labels": node_labels,
            "edge_index": edge_index,
            "edge_list": edge_list,
            "adj_matrix": adj_matrix,
        })

    return graphs


def prompts_generation(prompt,style,graphs):
    prompts = [] 
    if prompt == 'paper':
        with open("Prompts/paper.txt", "r") as f:
                template = f.read()
    elif prompt == 'new':
         with open("Prompts/new.txt", "r") as f:
                         template = f.read()
    else:
        raise ValueError("prompt should be 'paper' or 'new'")
           
    if style == 'edge_list' or style == 'edge_index' or style == 'adj_matrix':
        for i in range(0, len(graphs), 2):  
            g1, g2 = graphs[i], graphs[i + 1]
            prompts.append( template.format(
            graph1=g1[style],
            graph2=g2[style],
        ))
    else:
           raise ValueError("style should be 'edge_list', 'edge_index' or 'adj_matrix'")
    return prompts