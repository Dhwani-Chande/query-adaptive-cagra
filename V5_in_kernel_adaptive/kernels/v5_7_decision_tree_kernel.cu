__device__ __forceinline__ double predict_tree(const float* x) {
    if (x[7] <= 1.50000000000000000e+00) {
        if (x[5] <= 6.76512718200683594e-06) {
            if (x[3] <= -4.59946140646934509e-01) {
                if (x[9] <= 8.85000000000000000e+01) {
                    if (x[8] <= 1.45050000000000000e+03) {
                        return 7.96156485929993066e-03;
                    } else {
                        return 9.00692840646651338e-02;
                    }
                } else {
                    if (x[3] <= -6.49127483367919922e-01) {
                        return 2.09432998467563442e-02;
                    } else {
                        return 1.42678660669665169e-01;
                    }
                }
            } else {
                if (x[9] <= 8.60000000000000000e+01) {
                    if (x[0] <= 1.00000000000000000e+02) {
                        return 1.71144278606965183e-01;
                    } else {
                        return 5.00000000000000028e-02;
                    }
                } else {
                    if (x[3] <= -4.28957670927047729e-01) {
                        return 4.01418439716312081e-01;
                    } else {
                        return 6.90235690235690202e-01;
                    }
                }
            }
        } else {
            if (x[3] <= -4.78859663009643555e-01) {
                if (x[3] <= -6.50188028812408447e-01) {
                    if (x[9] <= 1.18500000000000000e+02) {
                        return 6.48148148148148112e-02;
                    } else {
                        return 1.70520231213872830e-01;
                    }
                } else {
                    if (x[9] <= 1.01500000000000000e+02) {
                        return 1.32275132275132268e-01;
                    } else {
                        return 3.62663495838287775e-01;
                    }
                }
            } else {
                if (x[9] <= 8.85000000000000000e+01) {
                    if (x[9] <= 2.55000000000000000e+01) {
                        return 7.33333333333333337e-02;
                    } else {
                        return 2.18370883882149036e-01;
                    }
                } else {
                    if (x[3] <= -4.44360598921775818e-01) {
                        return 4.86454652532391063e-01;
                    } else {
                        return 7.18750000000000000e-01;
                    }
                }
            }
        }
    } else {
        if (x[3] <= -6.66833728551864624e-01) {
            if (x[8] <= 2.07500000000000000e+02) {
                if (x[1] <= -7.50447183847427368e-01) {
                    if (x[1] <= -8.28085035085678101e-01) {
                        return 4.36507936507936484e-02;
                    } else {
                        return 1.51063829787234039e-01;
                    }
                } else {
                    return 3.05785123966942129e-01;
                }
            } else {
                if (x[0] <= 1.50000000000000000e+01) {
                    if (x[8] <= 2.47500000000000000e+02) {
                        return 3.84000000000000008e-01;
                    } else {
                        return 7.25848563968668370e-01;
                    }
                } else {
                    if (x[9] <= 1.19500000000000000e+02) {
                        return 1.10307414104882456e-01;
                    } else {
                        return 3.44827586206896575e-01;
                    }
                }
            }
        } else {
            if (x[0] <= 3.00000000000000000e+01) {
                if (x[3] <= -4.67740803956985474e-01) {
                    if (x[0] <= 1.50000000000000000e+01) {
                        return 7.55033557046979831e-01;
                    } else {
                        return 5.15617253346554283e-01;
                    }
                } else {
                    if (x[0] <= 1.50000000000000000e+01) {
                        return 9.46061906221268734e-01;
                    } else {
                        return 8.35623159960745876e-01;
                    }
                }
            } else {
                if (x[3] <= -4.63741838932037354e-01) {
                    if (x[0] <= 6.00000000000000000e+01) {
                        return 3.18709677419354853e-01;
                    } else {
                        return 1.54121863799283165e-01;
                    }
                } else {
                    if (x[9] <= 7.15000000000000000e+01) {
                        return 3.74821173104434913e-01;
                    } else {
                        return 6.69007901668129956e-01;
                    }
                }
            }
        }
    }
}


#define L 128
#define K 10
#define SEEDS 32

extern "C" __global__
void graph_search(
    const float* data,
    const unsigned int* graph,
    const float* queries,
    const int* query_ids,
    unsigned int* visited,
    int* output,
    float* output_dist,
    int* executed_iterations,
    
    int* distance_count,
    
    

    int n,
    int dim,
    int degree,
    int max_iters,
    const float* model_weights,
    float model_bias,
    double stop_probability,
    int adaptive_enabled
) {
    int qid = blockIdx.x;
    int tid = threadIdx.x;

    __shared__ int ids[L];
    __shared__ float dists[L];
    __shared__ int expanded[L];
    __shared__ float temp_dist[64];
    __shared__ int nodes[64];

    __shared__ int parent;
    __shared__ int count;
    __shared__ int evaluations;
    __shared__ int iterations;
    __shared__ int should_stop;

    __shared__ float local_features[10];
    __shared__ int local_checkpoint_ids[2 * K];
    __shared__ int last_checkpoint;

    const int words_per_query = (n + 31) / 32;

    unsigned int* seen =
        visited + (long long)qid * words_per_query;

    const float* query =
        queries + (long long)qid * dim;

    // Initialize candidate buffers
    for (int i = tid; i < L; i += blockDim.x) {
        ids[i] = -1;
        dists[i] = 1e30f;
        expanded[i] = 0;
    }

    if (tid == 0) {
        count = 0;
        evaluations = 0;
        iterations = 0;
        should_stop = 0;
        last_checkpoint = -1;
    }

    __syncthreads();

    // Select initial entry nodes
    if (tid < SEEDS) {
        unsigned int hash =
            (unsigned int)(query_ids[qid] + 1) * 747796405u
            + (unsigned int)(tid + 1) * 2891336453u;

        hash ^= hash >> 16;

        int node = hash % n;
        nodes[tid] = node;

        float dist = 0.0f;

        for (int j = 0; j < dim; j++) {
            
dist -= query[j] *
        data[(long long)node * dim + j];

        }

        temp_dist[tid] = dist;
    }

    __syncthreads();

    // Insert seeds into sorted candidate list
    if (tid == 0) {
        evaluations = SEEDS;

        for (int s = 0; s < SEEDS; s++) {
            int node = nodes[s];

            if ((seen[node >> 5] & (1u << (node & 31)))) continue;
            seen[node >> 5] |= (1u << (node & 31));

            float dist = temp_dist[s];
            int pos = count;

            while (pos > 0 &&
                   dists[pos - 1] > dist) {
                ids[pos] = ids[pos - 1];
                dists[pos] = dists[pos - 1];
                expanded[pos] = expanded[pos - 1];
                pos--;
            }

            ids[pos] = node;
            dists[pos] = dist;
            expanded[pos] = 0;
            count++;
        }
    }

    __syncthreads();

    // Main graph traversal
    for (int iter = 0; iter < max_iters; iter++) {

        if (tid == 0) {
            parent = -1;

            for (int i = 0; i < count; i++) {
                if (!expanded[i]) {
                    parent = ids[i];
                    expanded[i] = 1;
                    break;
                }
            }
        }

        __syncthreads();

        // No remaining candidates
        if (parent == -1) break;

        // Select unvisited neighbors
        if (tid == 0) {
            for (int i = 0; i < degree; i++) {
                int node =
                    graph[(long long)parent * degree + i];

                nodes[i] = -1;

                if (node >= 0 && node < n &&
                    !(seen[node >> 5] & (1u << (node & 31)))) {
                    seen[node >> 5] |= (1u << (node & 31));
                    nodes[i] = node;
                    evaluations++;
                }
            }
        }

        __syncthreads();

        // Parallel distance calculations
        if (tid < degree) {
            int node = nodes[tid];
            float dist = 1e30f;

            if (node >= 0) {
                dist = 0.0f;

                for (int j = 0; j < dim; j++) {
                    
dist -= query[j] *
        data[(long long)node * dim + j];

                }
            }

            temp_dist[tid] = dist;
        }

        __syncthreads();

        // Merge neighbors into candidate buffer
        if (tid == 0) {
            for (int s = 0; s < degree; s++) {
                int node = nodes[s];
                float dist = temp_dist[s];

                if (node < 0) continue;

                if (count == L &&
                    dist >= dists[L - 1]) {
                    continue;
                }

                int pos = (count < L)
                    ? count : L - 1;

                while (pos > 0 &&
                       dists[pos - 1] > dist) {
                    ids[pos] = ids[pos - 1];
                    dists[pos] = dists[pos - 1];
                    expanded[pos] = expanded[pos - 1];
                    pos--;
                }

                ids[pos] = node;
                dists[pos] = dist;
                expanded[pos] = 0;

                if (count < L) count++;
            }

            
            iterations++;

            int checkpoint = -1;

            if (iterations == 5) checkpoint = 0;
            if (iterations == 10) checkpoint = 1;
            if (iterations == 20) checkpoint = 2;
            if (iterations == 40) checkpoint = 3;
            if (iterations == 80) checkpoint = 4;
            if (iterations == 120) checkpoint = 5;

            if (checkpoint >= 0 && count >= K) {

                int slot = checkpoint & 1;
                int offset = slot * 5;

                float sum_dist = 0.0f;
                int unexplored = 0;

                for (int i = 0; i < K; i++) {
                    sum_dist += dists[i];

                    local_checkpoint_ids[slot * K + i] = ids[i];
                }

                for (int i = 0; i < count; i++) {
                    if (!expanded[i]) {
                        unexplored++;
                    }
                }

                local_features[offset + 0] = dists[0];
                local_features[offset + 1] = sum_dist / K;
                local_features[offset + 2] = dists[K - 1];
                local_features[offset + 3] = evaluations;
                
                local_features[offset + 4] = unexplored;

                // V5.3: Adaptive stopping prediction
                if (adaptive_enabled &&
                    checkpoint > 0 &&
                    unexplored > 0) {

                    int prev_slot = (checkpoint - 1) & 1;
                    int prev_offset = prev_slot * 5;

                    if (last_checkpoint == checkpoint - 1 &&
                        isfinite(local_features[prev_offset])) {

                        // Count newly introduced top-K candidates
                        int turnover = 0;

                        for (int i = 0; i < K; i++) {

                            bool found = false;

                            for (int j = 0; j < K; j++) {

                                int previous_id =
                                    local_checkpoint_ids[prev_slot * K + j];

                                if (ids[i] == previous_id) {
                                    found = true;
                                    break;
                                }
                            }

                            if (!found) turnover++;
                        }

                        // Match Python model feature order
                        float x[10];

                        x[0] = (float)iterations;

                        x[1] = local_features[offset + 0];
                        x[2] = local_features[offset + 1];
                        x[3] = local_features[offset + 2];

                        x[4] = local_features[prev_offset + 0]
                             - local_features[offset + 0];

                        x[5] = local_features[prev_offset + 1]
                             - local_features[offset + 1];

                        x[6] = local_features[prev_offset + 2]
                             - local_features[offset + 2];

                        x[7] = (float)turnover;

                        x[8] = local_features[offset + 3]
                             - local_features[prev_offset + 3];

                        x[9] = (float)unexplored;

                        // Logistic regression weighted sum
                        double probability = predict_tree(x);

                        // Stop when continuation probability
                        // falls below the selected threshold
                        if (probability < stop_probability) {
                            should_stop = 1;
                        }
                    }
                }

                last_checkpoint = checkpoint;

            }
        }

        __syncthreads();

        if (should_stop) break;
    }

    // Return final nearest neighbors
    if (tid < K) {
        output[qid * K + tid] = ids[tid];
        output_dist[qid * K + tid] = dists[tid];
    }

    if (tid == 0) {
        executed_iterations[qid] = iterations;
        distance_count[qid] = evaluations;
    }
}
