// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The LanceDB Authors

//! Commit-window semantics.
//!
//! A write that is cancelled while its commit is in flight cannot be reported
//! as "nothing happened": if the commit reached storage, the write happened.
//! These tests pin both ends of that window.
//!
//! Requires `--features test-fixtures`, which compiles the commit barrier used
//! to stop a write exactly at the commit boundary.

#![cfg(feature = "test-fixtures")]

use std::sync::Arc;
use std::time::Duration;

use arrow_array::{Int64Array, RecordBatch, RecordBatchReader};
use arrow_schema::{ArrowError, DataType, Field, Schema, SchemaRef};
use futures::FutureExt;
use futures::future::BoxFuture;
use lancedb::expr::{col, lit};
use lancedb::index::Index;
use lancedb::table::datafusion::insert::commit_hook::{self, CommitHook};
use lancedb::table::{
    AddDataMode, ColumnAlteration, CompactionOptions, FieldMetadataUpdate, MetadataUpdate,
    NewColumnTransform, OptimizeAction, RTEWriteSpec,
};
use lancedb::{BasePath, Connection, Table, connect};

fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]))
}

fn batch(start: i64, rows: i64) -> RecordBatch {
    let ids: Vec<i64> = (start..start + rows).collect();
    RecordBatch::try_new(schema(), vec![Arc::new(Int64Array::from(ids))]).unwrap()
}

fn empty_batch() -> RecordBatch {
    RecordBatch::try_new(
        schema(),
        vec![Arc::new(Int64Array::from(Vec::<i64>::new()))],
    )
    .unwrap()
}

async fn fresh_table(name: &str) -> lancedb::Table {
    let db = connect("memory://").execute().await.unwrap();
    db.create_table(name, empty_batch())
        .execute()
        .await
        .unwrap()
}

struct SlowReader {
    schema: SchemaRef,
    remaining: usize,
    next_start: i64,
    delay: Duration,
}

impl Iterator for SlowReader {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        std::thread::sleep(self.delay);
        self.remaining -= 1;
        let batch = batch(self.next_start, 10_000);
        self.next_start += 10_000;
        Some(Ok(batch))
    }
}

impl RecordBatchReader for SlowReader {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

/// Cancel right after the commit returned: the data is durable, so the caller
/// sees a cancellation but the write must nevertheless be visible.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancel_after_commit_keeps_the_write_visible() {
    let table = fresh_table("cancel_after_commit").await;
    let base_version = table.version().await.unwrap();
    let table_uri = table.uri().await.unwrap();

    let hook = CommitHook::new();
    commit_hook::install(&table_uri, hook.clone());

    let reader = SlowReader {
        schema: schema(),
        remaining: 4,
        next_start: 0,
        delay: Duration::from_millis(20),
    };
    let table_for_task = table.clone();
    let task = tokio::spawn(async move {
        table_for_task
            .add(Box::new(reader) as Box<dyn RecordBatchReader + Send>)
            .write_parallelism(2)
            .execute()
            .await
    });

    hook.before_reached.acquire().await.unwrap().forget();
    hook.before_gate.add_permits(1);
    hook.commit_before_update_gate.add_permits(1);
    hook.after_reached.acquire().await.unwrap().forget();
    task.abort();
    let _ = task.await;
    commit_hook::clear(&table_uri);
    hook.after_gate.add_permits(1);

    tokio::time::sleep(Duration::from_millis(500)).await;

    assert_eq!(
        table.count_rows(None).await.unwrap(),
        40_000,
        "a commit that reached storage must be visible"
    );
    assert_eq!(
        table.version().await.unwrap(),
        base_version + 1,
        "the version must advance exactly once"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancellation_defers_progress_completion_until_commit_update_finishes() {
    let table = fresh_table("progress_commit_window").await;
    let table_uri = table.uri().await.unwrap();
    let hook = CommitHook::new();
    commit_hook::install(&table_uri, hook.clone());
    let partition_zero_dropped = hook.partition_dropped_signal(0);
    let partition_one_dropped = hook.partition_dropped_signal(1);

    let (done, mut events) = tokio::sync::mpsc::unbounded_channel();
    let table_for_task = table.clone();
    let task = tokio::spawn(async move {
        table_for_task
            .add(batch(0, 10_000))
            .progress(move |progress| {
                if progress.done() {
                    done.send(progress.active_tasks()).unwrap();
                }
            })
            .write_parallelism(2)
            .execute()
            .await
    });

    hook.before_gate.add_permits(1);
    tokio::time::timeout(
        Duration::from_secs(5),
        hook.commit_before_update_reached.acquire(),
    )
    .await
    .expect("commit did not reach the update window")
    .unwrap()
    .forget();
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    tokio::time::timeout(Duration::from_secs(5), async {
        partition_zero_dropped.acquire().await.unwrap().forget();
        partition_one_dropped.acquire().await.unwrap().forget();
    })
    .await
    .expect("partition tasks did not drop after cancellation");
    assert!(
        matches!(
            events.try_recv(),
            Err(tokio::sync::mpsc::error::TryRecvError::Empty)
        ),
        "cancellation must not emit done while commit update is blocked"
    );
    hook.after_gate.add_permits(1);
    hook.commit_before_update_gate.add_permits(1);
    tokio::time::timeout(Duration::from_secs(5), async {
        assert_eq!(events.recv().await, Some(0));
        assert_eq!(table.version().await.unwrap(), 2);
        assert_eq!(events.recv().await, None, "duplicate terminal callback");
    })
    .await
    .expect("progress callback did not finish");
    commit_hook::clear(&table_uri);
}

/// Cancel between the commit and the handle update.
///
/// The commit task is detached from the caller's future, so the table handle
/// the caller holds must converge to the committed state instead of staying at
/// the previous version.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancel_between_commit_and_update_converges() {
    let dir = std::env::temp_dir().join(format!("lancedb-commit-window-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let uri = dir.to_string_lossy().to_string();

    let db = connect(&uri).execute().await.unwrap();
    let table = db
        .create_table("commit_window", empty_batch())
        .execute()
        .await
        .unwrap();
    let base_version = table.version().await.unwrap();
    let table_uri = table.uri().await.unwrap();

    let hook = CommitHook::new();
    commit_hook::install(&table_uri, hook.clone());

    let reader = SlowReader {
        schema: schema(),
        remaining: 4,
        next_start: 0,
        delay: Duration::from_millis(20),
    };
    let table_for_task = table.clone();
    let task = tokio::spawn(async move {
        table_for_task
            .add(Box::new(reader) as Box<dyn RecordBatchReader + Send>)
            .write_parallelism(2)
            .execute()
            .await
    });

    hook.before_reached.acquire().await.unwrap().forget();
    hook.before_gate.add_permits(1);
    hook.commit_before_update_reached
        .acquire()
        .await
        .unwrap()
        .forget();
    task.abort();
    let _ = task.await;
    commit_hook::clear(&table_uri);
    hook.commit_before_update_gate.add_permits(1);

    tokio::time::sleep(Duration::from_millis(800)).await;

    assert_eq!(
        table.count_rows(None).await.unwrap(),
        40_000,
        "the commit must be visible through the caller's handle"
    );
    assert_eq!(table.version().await.unwrap(), base_version + 1);

    // An independent handle must observe the same state on storage.
    let db2 = connect(&uri).execute().await.unwrap();
    let fresh = db2.open_table("commit_window").execute().await.unwrap();
    assert_eq!(fresh.count_rows(None).await.unwrap(), 40_000);
    assert_eq!(fresh.version().await.unwrap(), base_version + 1);

    let _ = std::fs::remove_dir_all(&dir);
}

// The handle can move after a commit but before add returns its receipt.
#[rstest::rstest]
#[case::concurrent_append(false)]
#[case::concurrent_checkout(true)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn append_reports_its_own_commit_version(#[case] pin: bool) {
    let table = fresh_table(if pin { "receipt_pin" } else { "receipt_append" }).await;
    let base = table.version().await.unwrap();
    let uri = table.uri().await.unwrap();
    let hook = CommitHook::new();
    hook.before_gate.add_permits(1);
    hook.commit_before_update_gate.add_permits(1);
    commit_hook::install(&uri, hook.clone());

    let first_writer = table.clone();
    let first = tokio::spawn(async move { first_writer.add(batch(11, 1)).execute().await });
    tokio::time::timeout(Duration::from_secs(15), hook.after_reached.acquire())
        .await
        .expect("first append did not commit")
        .unwrap()
        .forget();
    commit_hook::clear(&uri);
    if pin {
        table.checkout(base).await.unwrap();
    } else {
        let second = table.add(batch(22, 1)).execute().await.unwrap();
        assert_eq!(second.version, base + 2);
    }
    hook.after_gate.add_permits(1);

    let receipt = first.await.unwrap().unwrap();
    assert_eq!(receipt.version, base + 1);
    assert_eq!(
        table.version().await.unwrap(),
        if pin { base } else { base + 2 }
    );
    table.checkout(receipt.version).await.unwrap();
    assert_eq!(table.count_rows(None).await.unwrap(), 1);
    assert_eq!(
        table.count_rows(Some("id = 11".to_owned())).await.unwrap(),
        1
    );
}

/// Every write below commits through the same step. `merge_insert`, `update`,
/// index builds and compaction commit inside Lance and are not covered.
#[derive(Debug, Clone, Copy)]
enum Write {
    DeleteSql,
    DeleteExpr,
    AddNullColumn,
    AddMixedColumns,
    AddMixedColumnsToEmptyTable,
    RenameColumn,
    DropColumn,
    FieldMetadata,
    TableMetadata,
    Config,
    SchemaMetadata,
    PrimaryKey,
    DropIndex,
    AddBases,
    EnableRte,
    DisableRte,
    StagedWrite,
}

fn two_columns(start: i64, rows: i64) -> RecordBatch {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("value", DataType::Int64, false),
    ]);
    let ids = Arc::new(Int64Array::from_iter_values(start..start + rows));
    RecordBatch::try_new(Arc::new(schema), vec![ids.clone(), ids]).unwrap()
}

/// Create a table for `write`. Returns the handle the write goes through and
/// the write itself, which starts when it is first polled.
async fn prepare(
    db: &Connection,
    write: Write,
) -> lancedb::Result<(Table, BoxFuture<'static, lancedb::Result<()>>)> {
    let rows = match write {
        Write::AddMixedColumnsToEmptyTable => 0,
        _ => 10,
    };
    let table = db
        .create_table("cancelled_write", two_columns(0, rows))
        .execute()
        .await?;
    let handle = table.clone();
    let update = MetadataUpdate::new().set("owner", "search");
    let notes = || {
        let note = Field::new("note", DataType::Utf8, true);
        NewColumnTransform::AllNulls(Arc::new(Schema::new(vec![note])))
    };
    let future = match write {
        Write::DeleteSql => async move { table.delete("id > 5").await.map(drop) }.boxed(),
        Write::DeleteExpr => {
            async move { table.delete(&col("id").gt(lit(5_i64))).await.map(drop) }.boxed()
        }
        Write::AddNullColumn => {
            let add = table.add_columns().transform(notes());
            async move { add.execute().await.map(drop) }.boxed()
        }
        Write::AddMixedColumns | Write::AddMixedColumnsToEmptyTable => {
            let doubled = vec![("doubled".to_string(), "id * 2".to_string())];
            let add = table
                .add_columns()
                .transform(NewColumnTransform::SqlExpressions(doubled))
                .transform(notes());
            async move { add.execute().await.map(drop) }.boxed()
        }
        Write::RenameColumn => async move {
            let rename = ColumnAlteration::new("value".into()).rename("score".into());
            table.alter_columns(&[rename]).await.map(drop)
        }
        .boxed(),
        Write::DropColumn => async move { table.drop_columns(&["value"]).await.map(drop) }.boxed(),
        Write::FieldMetadata => async move {
            let unit = FieldMetadataUpdate::new("value").set("unit", "ms");
            table.update_field_metadata(&[unit]).await.map(drop)
        }
        .boxed(),
        Write::TableMetadata => {
            async move { table.update_metadata(update).await.map(drop) }.boxed()
        }
        Write::Config => async move { table.update_config(update).await.map(drop) }.boxed(),
        Write::SchemaMetadata => {
            async move { table.update_schema_metadata(update).await.map(drop) }.boxed()
        }
        Write::PrimaryKey => async move { table.set_unenforced_primary_key(["id"]).await }.boxed(),
        Write::DropIndex => {
            table
                .create_index(&["id"], Index::BTree(Default::default()))
                .name("id_idx".into())
                .execute()
                .await?;
            async move { table.drop_index("id_idx").await }.boxed()
        }
        Write::AddBases => {
            let media = std::path::Path::new(db.uri()).join("media");
            std::fs::create_dir_all(&media).unwrap();
            let media = url::Url::from_file_path(media).unwrap().to_string();
            async move {
                let base = BasePath::new(0, media, Some("media".into()), false);
                table.add_bases(vec![base]).await
            }
            .boxed()
        }
        Write::EnableRte => {
            table.set_unenforced_primary_key(["id"]).await?;
            async move { table.enable_rte(RTEWriteSpec::unsharded()).await }.boxed()
        }
        Write::DisableRte => {
            table.set_unenforced_primary_key(["id"]).await?;
            table.enable_rte(RTEWriteSpec::unsharded()).await?;
            async move { table.disable_rte().await }.boxed()
        }
        Write::StagedWrite => {
            let staged = table.begin_write(AddDataMode::Append).await?;
            staged.add(two_columns(10, 5)).execute().await?;
            async move { staged.commit().await.map(drop) }.boxed()
        }
    };
    Ok((handle, future))
}

/// Cancel `write` between its commit and the update of `table`, then check that
/// `table` still reaches the version a new handle sees.
async fn assert_cancelled_write_updates_handle(
    db: &Connection,
    table: &Table,
    write: BoxFuture<'static, lancedb::Result<()>>,
) {
    let base = table.version().await.unwrap();
    let uri = table.uri().await.unwrap();
    let hook = CommitHook::new();
    commit_hook::install(&uri, hook.clone());
    let limit = Duration::from_secs(15);

    let task = tokio::spawn(write);
    tokio::time::timeout(limit, hook.commit_before_update_reached.acquire())
        .await
        .expect("the write did not commit")
        .unwrap()
        .forget();
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());

    hook.commit_before_update_gate.add_permits(1);
    // If the update was cancelled too, this times out and the last assertion
    // reports the stale version.
    let _ = tokio::time::timeout(limit, hook.after_reached.acquire()).await;
    hook.after_gate.add_permits(1);
    commit_hook::clear(&uri);

    let fresh = db.open_table(table.name()).execute().await.unwrap();
    let committed = fresh.version().await.unwrap();
    assert!(committed > base, "the write must have committed");
    assert_eq!(
        table.version().await.unwrap(),
        committed,
        "the handle must reach the version its own write committed"
    );
}

#[rstest::rstest]
#[case::delete_sql(Write::DeleteSql)]
#[case::delete_expr(Write::DeleteExpr)]
#[case::add_null_column(Write::AddNullColumn)]
#[case::add_mixed_columns(Write::AddMixedColumns)]
#[case::add_mixed_columns_to_empty_table(Write::AddMixedColumnsToEmptyTable)]
#[case::rename_column(Write::RenameColumn)]
#[case::drop_column(Write::DropColumn)]
#[case::field_metadata(Write::FieldMetadata)]
#[case::table_metadata(Write::TableMetadata)]
#[case::config(Write::Config)]
#[case::schema_metadata(Write::SchemaMetadata)]
#[case::primary_key(Write::PrimaryKey)]
#[case::drop_index(Write::DropIndex)]
#[case::add_bases(Write::AddBases)]
#[case::enable_rte(Write::EnableRte)]
#[case::disable_rte(Write::DisableRte)]
#[case::staged_write(Write::StagedWrite)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancelled_write_updates_handle(#[case] write: Write) {
    let dir = tempfile::tempdir().unwrap();
    let db = connect(dir.path().to_str().unwrap())
        .execute()
        .await
        .unwrap();
    let (table, future) = prepare(&db, write).await.unwrap();
    assert_cancelled_write_updates_handle(&db, &table, future).await;
}

#[cfg(feature = "experimental-functions")]
#[rstest::rstest]
#[case::column(false)]
#[case::materialized_view(true)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancelled_refresh_updates_handle(#[case] view: bool) {
    let dir = tempfile::tempdir().unwrap();
    let db = connect(dir.path().to_str().unwrap())
        .execute()
        .await
        .unwrap();
    let source = db
        .create_table("source", two_columns(0, 10))
        .execute()
        .await
        .unwrap();
    let (table, future) = if view {
        let view = db
            .create_materialized_view("copy", "source")
            .with_no_data(true)
            .execute()
            .await
            .unwrap();
        let table = view.table().clone();
        let refresh = async move { view.refresh().execute().await.map(drop) };
        (table, refresh.boxed())
    } else {
        source
            .add_columns()
            .computed("doubled", "id * 2")
            .execute()
            .await
            .unwrap();
        let table = source.clone();
        let refresh = async move { source.refresh_column("doubled").await.map(drop) };
        (table, refresh.boxed())
    };
    assert_cancelled_write_updates_handle(&db, &table, future).await;
}

/// A delete that loses to a compaction must find its rows again in the new
/// files and commit, not fail or delete the wrong rows.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn delete_retries_after_a_concurrent_compaction() {
    let dir = tempfile::tempdir().unwrap();
    let db = connect(dir.path().to_str().unwrap())
        .execute()
        .await
        .unwrap();
    let table = db
        .create_table("delete_retry", batch(0, 10))
        .execute()
        .await
        .unwrap();
    table.add(batch(10, 10)).execute().await.unwrap();

    // `table` keeps reading the version before this compaction.
    let other = db.open_table("delete_retry").execute().await.unwrap();
    let stats = other
        .optimize(OptimizeAction::Compact {
            options: CompactionOptions::default(),
            remap_options: None,
        })
        .await
        .unwrap();
    assert!(stats.compaction.unwrap().fragments_removed > 0);

    let result = table.delete("id >= 5 AND id < 15").await.unwrap();
    assert_eq!(result.num_deleted_rows, 10);
    assert_eq!(result.version, table.version().await.unwrap());
    assert_eq!(table.count_rows(None).await.unwrap(), 10);
    let survivors = table
        .count_rows(Some("id < 5 OR id >= 15".to_owned()))
        .await
        .unwrap();
    assert_eq!(survivors, 10);
}
