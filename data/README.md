# Data

Nothing in `data/raw/` or `data/processed/` is committed. Each teammate downloads it with:

```bash
python scripts/download_data.py
```

## What gets downloaded

| Dataset | Files | Compressed size | Where it lands |
| --- | --- | --- | --- |
| Alibaba PAI GPU trace (core) | `pai_job_table`, `pai_task_table`, `pai_group_tag_table`, `pai_machine_spec`, `pai_instance_table` | ~810 MB | `data/raw/alibaba/*.csv` + `*.header` |
| Alibaba PAI GPU trace (optional, `--all`) | `pai_sensor_table`, `pai_machine_metric` | ~590 MB | `data/raw/alibaba/` |
| Helios (robustness check) | `data.zip`: 4 clusters, `cluster_log.csv` + `cluster_gpu_number.csv` each | 36 MB | `data/raw/helios/` |

The Alibaba CSVs have **no header row**. Column names are in the matching `.header` file, e.g.:

```python
import pandas as pd
cols = open("data/raw/alibaba/pai_job_table.header").read().strip().split(",")
jobs = pd.read_csv("data/raw/alibaba/pai_job_table.csv", header=None, names=cols)
```

## Sources and citation

- Alibaba PAI trace (cluster-trace-gpu-v2020): https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020
  Cite: Weng et al., "MLaaS in the Wild: Workload Analysis and Scheduling in Large-Scale Heterogeneous GPU Clusters," NSDI 2022.
- Helios: https://github.com/S-Lab-System-Group/HeliosData (CC-BY-4.0)
  Cite: Hu et al., "Characterization and Prediction of Deep Learning Workloads in Large-Scale GPU Datacenters," SC 2021.

## Manual download (if the script fails)

- Alibaba tables: `https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2020GPUTraces/<table>.tar.gz`
  Mirror: https://github.com/qzweng/clusterdata-cluster-trace-gpu-v2020-data
- Alibaba headers: `https://raw.githubusercontent.com/alibaba/clusterdata/master/cluster-trace-gpu-v2020/data/<table>.header`
- Helios: https://github.com/S-Lab-System-Group/HeliosData/raw/master/data.zip

Put the extracted `.csv` and `.header` files in `data/raw/alibaba/` and the unzipped Helios folders in `data/raw/helios/`.
