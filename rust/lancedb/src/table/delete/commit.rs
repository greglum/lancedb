// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The LanceDB Authors

//! The commit loop behind [`super::execute_delete`].
//!
//! Lance's own `DeleteBuilder::execute` finds the rows, commits, and retries
//! conflicts in one call, so a cancelled caller can lose the new version after
//! the commit landed. This runs the same steps through Lance's retry loop with
//! only the commit and the handle update outliving the caller.

use std::sync::Arc;

use datafusion_expr::Expr;
use futures::FutureExt;
use lance::Dataset;
use lance::dataset::transaction::Operation;
use lance::dataset::write::CommitArtifacts;
use lance::dataset::{CommitBuilder, DeleteBuilder, UncommittedDelete};
use lance_core::utils::tracing::{DATASET_DELETING_EVENT, TRACE_DATASET_EVENTS};
use lance_table::io::deletion::relative_deletion_file_path;
use lance_table_runtime::commit::retry::{RetryConfig, RetryExecutor, execute_with_retry};

use super::DeleteResult;
use crate::Result;
use crate::table::dataset::DatasetConsistencyWrapper;

/// Which rows to delete, resolved against the table schema.
#[derive(Clone)]
pub(super) enum DeleteFilter {
    Sql(String),
    Expr(Expr),
}

/// Delete the rows matching `filter`, starting from `dataset`, and store the
/// new version on `handle`.
pub(super) async fn delete_rows(
    handle: &DatasetConsistencyWrapper,
    dataset: Arc<Dataset>,
    filter: DeleteFilter,
) -> Result<DeleteResult> {
    if let DeleteFilter::Sql(predicate) = &filter {
        // `Dataset::delete` logs this before it runs a SQL delete.
        tracing::info!(target: TRACE_DATASET_EVENTS, event=DATASET_DELETING_EVENT, uri = dataset.uri(), predicate = predicate.as_str());
    }
    let attempt = DeleteAttempt {
        handle: handle.clone(),
        dataset: dataset.clone(),
        filter,
    };
    // The same retry limits as `DeleteBuilder::execute`.
    Ok(execute_with_retry(attempt, dataset, RetryConfig::default())
        .boxed()
        .await?)
}

#[derive(Clone)]
struct DeleteAttempt {
    handle: DatasetConsistencyWrapper,
    dataset: Arc<Dataset>,
    filter: DeleteFilter,
}

impl RetryExecutor<Dataset> for DeleteAttempt {
    type Data = UncommittedDelete;
    type Result = DeleteResult;

    async fn execute_impl(&self) -> lance::Result<UncommittedDelete> {
        let builder = match &self.filter {
            DeleteFilter::Sql(predicate) => {
                DeleteBuilder::new(self.dataset.clone(), predicate.as_str())
            }
            DeleteFilter::Expr(expr) => {
                DeleteBuilder::from_expr(self.dataset.clone(), expr.clone())
            }
        };
        builder.execute_uncommitted().await
    }

    async fn commit(
        &self,
        dataset: Arc<Dataset>,
        data: UncommittedDelete,
    ) -> lance::Result<DeleteResult> {
        let UncommittedDelete {
            transaction,
            affected_rows,
            num_deleted_rows,
        } = data;
        // Lance removes these files if it knows the commit did not land.
        let deletion_files: Vec<String> = match &transaction.operation {
            Operation::Delete {
                updated_fragments, ..
            } => updated_fragments
                .iter()
                .filter_map(|fragment| {
                    let file = fragment.deletion_file.as_ref()?;
                    (!file.is_inline()).then(|| relative_deletion_file_path(fragment.id, file))
                })
                .collect(),
            _ => Vec::new(),
        };
        let mut builder = CommitBuilder::new(dataset);
        if let Some(affected_rows) = affected_rows {
            builder = builder.with_affected_rows(affected_rows);
        }
        if !deletion_files.is_empty() {
            builder =
                builder.with_artifacts(CommitArtifacts::new().with_deletion_files(deletion_files));
        }
        self.handle
            .commit_and_update(async move {
                let dataset = builder.execute(transaction).await?;
                let version = dataset.version().version;
                Ok::<_, lance::Error>((
                    dataset,
                    DeleteResult {
                        num_deleted_rows,
                        version,
                    },
                ))
            })
            .await
    }

    fn update_dataset(&mut self, dataset: Arc<Dataset>) {
        self.dataset = dataset;
    }
}
