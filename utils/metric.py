import numpy as np

def calculate_precision_recall_f1(test_truth_list, test_prediction_list, topk):
    precisions = []
    recalls = []
    f1_scores = []
    for k in topk:
        precision_list = []
        recall_list = []
        f1_list = []
        for ind, test_truth in enumerate(test_truth_list):
            test_truth_index = set(test_truth)
            if len(test_truth_index) == 0:
                continue
            precision_dem = k
            recall_dem = len(test_truth_index)
            top_sorted_index = set(test_prediction_list[ind][0:k])
            hit_num = len(top_sorted_index.intersection(test_truth_index))
            precision_list.append(hit_num * 1.0 / (precision_dem + 1e-20))
            recall_list.append(hit_num * 1.0 / (recall_dem + 1e-20))
            f1_list.append(2 * precision_list[-1] * recall_list[-1] / (precision_list[-1] + recall_list[-1] + 1e-20))
        precision = np.mean(precision_list)
        recall = np.mean(recall_list)
        f1_score = np.mean(f1_list)
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1_score)
    return precisions, recalls, f1_scores

def calculate_mrr(test_truth_list, test_prediction_list, topk):
    mrrs = []
    for k in topk:
        mrr_list = []
        for ind, test_truth in enumerate(test_truth_list):
            test_truth_index = set(test_truth)
            if len(test_truth_index) == 0:
                continue
            top_sorted_index = test_prediction_list[ind][0:k]
            mrr = 0.0
            for index, itemid in enumerate(top_sorted_index):
                if itemid in test_truth_index:
                    mrr = 1.0 / (index + 1)
                    break
            mrr_list.append(mrr)
        mrrs.append(np.mean(mrr_list))
    return mrrs

def calculate_ndcg(test_truth_list, test_prediction_list, topk):
    ndcgs = []
    for k in topk:
        ndcg_list = []
        for ind, test_truth in enumerate(test_truth_list):
            test_truth_index = set(test_truth)
            if len(test_truth_index) == 0:
                continue
            top_sorted_index = test_prediction_list[ind][0:k]
            dcg = 0.0
            for index, itemid in enumerate(top_sorted_index):
                if itemid in test_truth_index:
                    dcg += 1.0 / np.log2(index + 2)
            ideal_hit_num = min(len(test_truth_index), k)
            idcg = 0.0
            for i in range(ideal_hit_num):
                idcg += 1.0 / np.log2(i + 2)
            ndcg = dcg / (idcg + 1e-20)
            ndcg_list.append(ndcg)
        ndcgs.append(np.mean(ndcg_list))
    return ndcgs

def calculate_all(test_truth_list, test_prediction_list, topk):
    precisions, recalls, f1_scores = calculate_precision_recall_f1(test_truth_list, test_prediction_list, topk)
    mrrs = calculate_mrr(test_truth_list, test_prediction_list, topk)
    ndcgs = calculate_ndcg(test_truth_list, test_prediction_list, topk)
    return precisions, recalls, f1_scores, mrrs, ndcgs


def group_fairness(test_truth_list, test_prediction_list, global_user_ids, attrs, k):
    """R23：群体公平性（敏感属性只在评测路径使用）。

    对每个敏感属性，按属性值分组算 Recall@k / NDCG@k，并给出最大组间差距。
    """
    result = {}
    for attr in ('gender', 'age_group', 'occupation'):
        vals_all = attrs.get(attr)
        if vals_all is None:
            continue
        vals = [vals_all[gid] for gid in global_user_ids]
        per_group = {}
        for v in sorted(set(vals), key=str):
            idxs = [i for i, x in enumerate(vals) if x == v]
            if len(idxs) < 2:
                continue
            truth = [test_truth_list[i] for i in idxs]
            pred = [test_prediction_list[i] for i in idxs]
            _, recalls, _, _, ndcgs = calculate_all(truth, pred, [k])
            per_group[str(v)] = {
                'n': len(idxs),
                'recall': float(recalls[0]),
                'ndcg': float(ndcgs[0]),
            }
        if not per_group:
            continue
        rs = [g['recall'] for g in per_group.values()]
        ns = [g['ndcg'] for g in per_group.values()]
        result[attr] = {
            'groups': per_group,
            'recall_gap': float(max(rs) - min(rs)),
            'ndcg_gap': float(max(ns) - min(ns)),
            'recall_std': float(np.std(rs)),
        }
    return result
