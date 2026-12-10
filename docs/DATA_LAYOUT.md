# Data layout

The repository does not redistribute CrohnIPI images or labels. Point the commands at your authorized local copy.

```text
data/
├── images/
│   ├── 00001.jpg
│   └── ...
└── CrohnIPI_labels.csv
```

The label CSV must contain `Frame` and `Label` by default. Override them with `--frame-column` and
`--label-column` when necessary.

Supported task labels:

- `binary`: `N`, `P`
- `ulceration`: `NU`, `U` (derived from the original seven-class labels)
- `lesion6`: `AU`, `E`, `O`, `S`, `U3-10`, `U>10`
- `grouped3`: `ULCERATIVE`, `INFLAMMATORY`, `STENOTIC` (exploratory notebook task)

For exact support-set control, use a JSON manifest like `examples/support_manifest.example.json`. Relative image paths
are resolved relative to the manifest file. This is preferable for paper reproduction because it records the precise
few-shot images rather than relying only on a random seed.
