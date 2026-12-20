# Eksperimentu uzskaite ar ClearML

[English](./tracking.md) · [Русский](./tracking.ru.md) · **Latviešu**

Instalējiet `digital-metrics[clearml]` un konfigurējiet piekļuvi ClearML. Pēc novērtēšanas ar `ClearMLTracker` nosūtiet rādītājus, failus, diagrammas un žurnālus uz eksperimenta uzdevumu. Pārbaudiet rezultātu ClearML saskarnē.

```bash
uv pip install "digital-metrics[clearml]"
```

```python
from digital_metrics import Evaluation, ClearMLTracker

ev = Evaluation(preds_df, split_df, iou_threshold=0.5)

with ClearMLTracker(project_name="detector", task_name="run-42") as tracker:
    ev(split="test", calibration_split="val")
    tracker.log_evaluation(ev)     # scalars + artifacts + plots + logs
```

```python
ClearMLTracker(
    task=None,                 # inject an existing clearml.Task, or let it Task.init one
    *,
    project_name="detector",   # used only when it creates the task
    task_name="run-42",
    output_uri=None,           # where ClearML stores artifacts/models
    attach_logs=True,          # install the loguru → ClearML console sink
    log_level="INFO",
    **task_init_kwargs,        # forwarded to Task.init
)
```

[Visas tēmas](README.lv.md)
