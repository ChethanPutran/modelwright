"""Planned contracts: data train screens (docs/design/d21-screen-api-contracts.md)."""

from __future__ import annotations

from fastapi import APIRouter

from backend.api.schemas.checkpoints import (
    Checkpoint,
    CheckpointList,
    CheckpointListRetention,
    CheckpointPromoteTarget,
    CheckpointRetentionPolicy,
)
from backend.api.schemas.datasets import (
    ClassCount,
    DatasetProducer,
    DatasetQualityCheck,
    DatasetSampleRef,
    DatasetSplits,
    DatasetStatistics,
    DatasetSummary,
    DatasetVersion,
    DatasetVersionDiff,
    DatasetVersionDiffSchemaChangesItem,
    Histogram,
    HistogramBinsItem,
    ImageStats,
)
from backend.api.schemas.recipes import (
    ExecutionAccepted,
    Recipe,
    RecipeFormField,
    RecipeFormOption,
    RecipeFormSection,
    RecipeRunRequest,
    RecipeSummary,
    RecipeWrite,
)
from backend.api.schemas.run_failures import (
    FailureAnalysis,
    FailureAnalysisFailedAt,
    FailureAnalysisMachineItem,
    FailureRun,
    FailureRunStep,
    RerunRequest,
    RerunRequestResumeFrom,
    SuggestedFix,
)
from backend.api.schemas.runs import (
    ReproducibilityCheck,
    RunComparison,
    RunComparisonMetricsItem,
    RunDetail,
    RunDetailOrigin,
    RunDetailStartedBy,
    RunRecord,
    RunRecordInputsItem,
    RunRecordRerunsItem,
    RunRecordStartedBy,
    RunStep,
)

router = APIRouter()


# Global accuracy after each of the fourteen rounds so far (GET /federated-jobs/{job_id}/rounds).

# Each site's part in round 14 (GET /federated-jobs/{job_id}/rounds/{round}/contributions).


Checkpoint.model_rebuild()
CheckpointList.model_rebuild()
CheckpointListRetention.model_rebuild()
CheckpointPromoteTarget.model_rebuild()
CheckpointRetentionPolicy.model_rebuild()
ClassCount.model_rebuild()
DatasetProducer.model_rebuild()
DatasetQualityCheck.model_rebuild()
DatasetSampleRef.model_rebuild()
DatasetSplits.model_rebuild()
DatasetStatistics.model_rebuild()
DatasetSummary.model_rebuild()
DatasetVersion.model_rebuild()
DatasetVersionDiff.model_rebuild()
DatasetVersionDiffSchemaChangesItem.model_rebuild()
ExecutionAccepted.model_rebuild()
FailureAnalysis.model_rebuild()
FailureAnalysisFailedAt.model_rebuild()
FailureRun.model_rebuild()
FailureRunStep.model_rebuild()
FailureAnalysisMachineItem.model_rebuild()
Histogram.model_rebuild()
HistogramBinsItem.model_rebuild()
ImageStats.model_rebuild()
Recipe.model_rebuild()
RecipeFormField.model_rebuild()
RecipeFormOption.model_rebuild()
RecipeFormSection.model_rebuild()
RecipeRunRequest.model_rebuild()
RecipeSummary.model_rebuild()
RecipeWrite.model_rebuild()
ReproducibilityCheck.model_rebuild()
RerunRequest.model_rebuild()
RerunRequestResumeFrom.model_rebuild()
RunComparison.model_rebuild()
RunComparisonMetricsItem.model_rebuild()
RunDetail.model_rebuild()
RunDetailOrigin.model_rebuild()
RunDetailStartedBy.model_rebuild()
RunRecord.model_rebuild()
RunRecordInputsItem.model_rebuild()
RunRecordRerunsItem.model_rebuild()
RunRecordStartedBy.model_rebuild()
RunStep.model_rebuild()
SuggestedFix.model_rebuild()


# The sweep's eighteen trials so far: the scatter, the best-so-far curve and the trial table.


