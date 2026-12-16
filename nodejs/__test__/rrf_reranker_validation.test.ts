// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The LanceDB Authors

import * as vm from "node:vm";
import { tableFromArrays } from "apache-arrow";
import { InvalidInputError, LanceError } from "../lancedb";
import type { RrfReranker as NativeRRFReranker } from "../lancedb/native";
import { RRFReranker } from "../lancedb/rerankers";

type LanceDbModule = typeof import("../lancedb");

async function captureRejection(promise: Promise<unknown>): Promise<unknown> {
  try {
    await promise;
  } catch (error) {
    return error;
  }
  throw new Error("Expected promise to reject");
}

describe("RRFReranker error isolation and input validation", () => {
  it("translates NativeRRFReranker.tryNew errors in RRFReranker.create", async () => {
    const directError = await captureRejection(RRFReranker.create(0));
    expect(directError).toBeInstanceOf(InvalidInputError);
    expect(directError).toBeInstanceOf(LanceError);
    if (!(directError instanceof InvalidInputError)) {
      throw directError;
    }
    expect(directError.code).toBe("InvalidInput");
    expect(directError.message).not.toContain("LanceError {");

    let firstLoad!: LanceDbModule;
    let secondLoad!: LanceDbModule;
    let runFirstCreate!: () => Promise<unknown>;
    let runSecondCreate!: () => Promise<unknown>;

    jest.isolateModules(() => {
      firstLoad = require("../lancedb") as LanceDbModule;
      runFirstCreate = () =>
        captureRejection(firstLoad.rerankers.RRFReranker.create(0));
    });
    jest.isolateModules(() => {
      secondLoad = require("../lancedb") as LanceDbModule;
      runSecondCreate = () =>
        captureRejection(secondLoad.rerankers.RRFReranker.create(0));
    });

    const secondError = await runSecondCreate();
    expect(secondError).toBeInstanceOf(secondLoad.InvalidInputError);

    const firstError = await runFirstCreate();
    expect(firstError).toBeInstanceOf(firstLoad.InvalidInputError);
    expect(firstError).toBeInstanceOf(firstLoad.LanceError);
    expect(firstError).not.toBeInstanceOf(secondLoad.InvalidInputError);
    expect(firstError).not.toBeInstanceOf(InvalidInputError);
  });

  it("keeps each SDK load's error subclasses for RRFReranker instance methods", async () => {
    let firstLoad!: LanceDbModule;
    let firstReranker!: InstanceType<LanceDbModule["rerankers"]["RRFReranker"]>;
    let runFirstInstanceError!: () => Promise<unknown>;

    jest.isolateModules(() => {
      firstLoad = require("../lancedb") as LanceDbModule;
      runFirstInstanceError = async () => {
        if (!firstReranker) {
          firstReranker = await firstLoad.rerankers.RRFReranker.create();
        }
        return captureRejection(firstReranker.rerankMultivector([]));
      };
    });

    const initialInstanceError = await runFirstInstanceError();
    expect(initialInstanceError).toBeInstanceOf(firstLoad.InvalidInputError);

    let secondLoad!: LanceDbModule;
    let runSecondLoad!: () => Promise<void>;
    jest.isolateModules(() => {
      secondLoad = require("../lancedb") as LanceDbModule;
      runSecondLoad = async () => {
        const secondReranker = await secondLoad.rerankers.RRFReranker.create();
        const instanceError = await captureRejection(
          secondReranker.rerankMultivector([]),
        );
        expect(instanceError).toBeInstanceOf(secondLoad.InvalidInputError);
      };
    });
    await runSecondLoad();

    const firstInstanceError = await runFirstInstanceError();
    expect(firstInstanceError).toBeInstanceOf(firstLoad.InvalidInputError);
    expect(firstInstanceError).toBeInstanceOf(firstLoad.LanceError);
    expect(firstInstanceError).not.toBeInstanceOf(secondLoad.InvalidInputError);
    expect(firstInstanceError).not.toBeInstanceOf(InvalidInputError);
    expect(firstInstanceError).not.toBeInstanceOf(LanceError);
  });

  it("throws when rerankHybrid receives a buffer with no record batches", async () => {
    const batch = tableFromArrays({
      _rowid: new BigUint64Array([1n]),
    }).batches[0];

    const fakeNative = {
      rerankHybrid: async () => Buffer.alloc(0),
    } as unknown as NativeRRFReranker;
    const reranker = new RRFReranker(fakeNative);

    await expect(reranker.rerankHybrid("query", batch, batch)).rejects.toThrow(
      "Expected an Arrow record batch from the RRF reranker",
    );
  });

  it("rejects non-object options in rerankMultivector", async () => {
    const reranker = await RRFReranker.create();
    const list = tableFromArrays({ _rowid: new BigUint64Array([1n]) });
    class CustomOptions {
      deduplicate = false;
    }

    for (const invalidOptions of [
      null,
      [],
      "false",
      42,
      true,
      new Date(),
      new Map(),
      new Set(),
      /re/,
      new CustomOptions(),
      Object.create(Object.create(null)),
      vm.runInNewContext(
        "new (class CustomOptions extends null { constructor() { return Object.create(new.target.prototype); } })()",
      ),
      () => undefined,
    ]) {
      await expect(
        reranker.rerankMultivector([list], invalidOptions as never),
      ).rejects.toThrow(TypeError);
    }

    const nullProtoOptions = Object.assign(Object.create(null), {
      deduplicate: false,
    }) as { deduplicate: boolean };
    const second = tableFromArrays({ _rowid: new BigUint64Array([1n]) });
    const fused = await reranker.rerankMultivector(
      [list, second],
      nullProtoOptions,
    );
    expect(fused.numRows).toBe(2);

    const crossRealmOptions = vm.runInNewContext(
      "({ deduplicate: false })",
    ) as {
      deduplicate: boolean;
    };
    const crossRealmFused = await reranker.rerankMultivector(
      [list, second],
      crossRealmOptions,
    );
    expect(crossRealmFused.numRows).toBe(2);

    const taggedOptions = {
      deduplicate: false,
      [Symbol.toStringTag]: "RrfOptions",
    };
    const taggedFused = await reranker.rerankMultivector(
      [list, second],
      taggedOptions,
    );
    expect(taggedFused.numRows).toBe(2);
  });

  it("captures deduplicate upfront before awaiting buffer serialization in rerankMultivector", async () => {
    const reranker = await RRFReranker.create();
    const first = tableFromArrays({ _rowid: new BigUint64Array([1n, 2n]) });
    const second = tableFromArrays({ _rowid: new BigUint64Array([2n, 1n]) });

    const mutableOptions = { deduplicate: false };
    const mutablePending = reranker.rerankMultivector(
      [first, second],
      mutableOptions,
    );
    mutableOptions.deduplicate = true;
    const mutableResult = await mutablePending;
    expect(mutableResult.numRows).toBe(4);

    let getterReads = 0;
    const getterOptions = {
      get deduplicate() {
        getterReads += 1;
        return false;
      },
    };
    const getterPending = reranker.rerankMultivector(
      [first, second],
      getterOptions,
    );
    expect(getterReads).toBe(1);
    const getterResult = await getterPending;
    expect(getterReads).toBe(1);
    expect(getterResult.numRows).toBe(4);
  });
});
