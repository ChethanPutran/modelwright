# Data

Data enters Modelwright in five ways and ends up in the same place: a dataset with numbered versions that any pipeline can
use.

## In short

- **Five ways in:** upload, import, collect, generate, label.
- **Data pipelines are graphs too.** Each step shows its effect on a sample before you build the whole dataset.
- **A built version remembers how it was made:** which pipeline revision, which inputs and which settings.
- **Checks look for trouble early:** missing values, duplicates, class balance, and rows shared by training and test data.
- **Collection is polite.** Scrapers keep to rate limits and `robots.txt`, and refuse private network addresses.

```mermaid
flowchart LR
  U["Upload<br/>files or zip"] --> DS
  H["Import<br/>hubs, storage"] --> DS
  G["Generate<br/>rows, texts, images"] --> DP
  L["Label<br/>images, rows"] --> DS
  C["Collect<br/>web, Hugging Face"] --> PR["Preprocess or<br/>Featurize step"]
  DS[("Dataset<br/>versions 1, 2, 3")] --> DP["Data pipeline<br/>clean, join, split"]
  DP -->|"new version"| DS
  DS --> T["Training"]
  PR --> T
```

## Ways in

| Way | What it takes | Where it goes |
|---|---|---|
| Upload | CSV, Parquet, JSON Lines, text, or a zip such as one image folder per class. 1 GB by default | A dataset version |
| Import from a hub | Hugging Face and the torchvision datasets. Kaggle and OpenML with the Dataset hubs plugin | A dataset version |
| Import from storage | Files you pick in S3, Google Cloud Storage, Azure, a Hugging Face bucket or an allowed folder | A dataset version |
| Collect | Web pages on a topic and Hugging Face rows. Wikipedia, arXiv, Gutenberg, Open Library and captioned images with the Scrapers plugin | A file the next step reads |
| Generate | A generator you configure | A dataset version |
| Label | Images or table rows, with the Labeling plugin | A dataset version with the labels |

Uploads are written to disk as they arrive, never held in memory. Zip files are checked for paths that leave the folder,
links, and sizes that grow out of proportion.

### Collecting

A collection step starts all its scrapers together. You can watch, pause or stop each one. When a source runs dry, its
share of the requested documents goes to the others. What was collected before a stop is kept.

### Generating

| Generator | Makes | Needs |
|---|---|---|
| Classification table, regression table | Tables with a known answer | Core |
| Table from a schema | Columns you describe | Core |
| Time series | Trend, season and noise you set | Core |
| Shapes | Simple labelled images | Core |
| Text from templates | Sentences from patterns | Core |
| Table like yours | Rows learned from a real table | Data generation plugin |
| Diffusion images, speech, texts by a language model | Media and text made by a model | Data generation plugin |

Verifiers then drop bad rows: invalid, duplicate or nearly duplicate ones, refusals, and rows that also appear in your test
data. For tables the platform can measure how close generated rows are to real ones, and whether training on them helps.

## Data pipelines

A data pipeline is a graph of small steps: sources, transforms, a split and an output. The core has 29 kinds of step, and
all plugins together bring it to 35.

| Group | Steps |
|---|---|
| Sources | Image folder, table file, hub dataset, generator |
| Images | Remove bad files, labels from CSV, resize and normalise, centre crop, augment, caption |
| Text | Clean, filter, remove near duplicates, chunk, template, filter by domain |
| Tables | Filter rows, select, rename or convert columns, drop or fill missing values, remove duplicates, sort, synthesise rows |
| Combine | Append, join |
| Finish | Split into training, validation and test, then write the dataset |

- **Preview** runs the steps on a sample and shows rows before and after, the schema, statistics and warnings.
- **Build** runs them on every row as a job and writes a new dataset version.
- **Framework.** Table steps run on the built-in row engine or on pandas; the Polars and Spark plugins add theirs.
- **Code.** The editor shows the same pipeline as YAML, and as a script for the chosen framework.
- **Training rows only.** Augmentation and synthetic rows can be limited to the training split. The Featurize step takes its
  scaling statistics from the training split.

## Looking at data

The dataset page shows samples, column statistics, distributions and correlations, and for a chosen target column the
class balance, a simple baseline score, the most useful features and columns that give the answer away. Large tables are
sampled, and the page says so.

## Where the code is

| Part | Code |
|---|---|
| Datasets, statistics, checks | `core/engines/datasets/` |
| Scrapers | `core/engines/data_collection/` |
| Generators and verifiers | `core/engines/data_generation/`, `core/features/data_generators/` |
| Data pipelines | `core/features/data_pipelines/` |
| Hubs and storage connections | `core/features/data_sources/` |
| Design | [D11](../design/d11-data-pipeline-architecture.md), [D25](../design/d25-data-generation.md) |

## Limits

- Zenodo is listed as a source but not built.
- Kaggle, OpenML, Google Cloud Storage and Azure were tested with stand-ins, not with the live services (ISS-0411).
- The **Fill missing** step computes a mean, median or most frequent value from the training rows only when a Split step
  comes before it. Without one it uses all rows, and the preview warns. Datasets built before 2027-01-01 used all rows in
  both cases; build them again (ISS-0724).
- Each preview runs all earlier steps again (ISS-0156).
- Kaggle and OpenML imports, like uploads, stop at the upload size limit.
