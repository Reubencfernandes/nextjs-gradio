// Runs in the Next.js process, before Next.js. A thread of its own ends the process if
// Python is gone, which otherwise nobody would do, or if Next.js is frozen, for example by
// an endless loop. After that, Python starts it again.
const { isMainThread, Worker } = require("node:worker_threads");

const parent = Number(process.env.NEXTJS_GRADIO_PARENT);

// Processes and threads that Next.js starts can load this file too.
if (isMainThread && process.ppid === parent) {
  const beats = new Int32Array(new SharedArrayBuffer(4));
  setInterval(() => Atomics.add(beats, 0, 1), 500).unref();
  const workerData = { beats, parent, timeout: Number(process.env.NEXTJS_GRADIO_FREEZE_TIMEOUT) };
  new Worker(`(${watch})()`, { eval: true, workerData }).unref();
}

function watch() {
  const { workerData } = require("node:worker_threads");
  const { beats, parent, timeout } = workerData;
  let last = 0;
  let missed = 0;

  function end(reason) {
    require("node:fs").writeSync(2, `* ${reason}\n`);
    process.kill(process.pid, "SIGKILL");
  }

  function parentIsAlive() {
    if (process.ppid !== parent) return false; // Linux and macOS give it a new parent
    try {
      return process.kill(parent, 0);
    } catch (error) {
      return error.code === "EPERM";
    }
  }

  // Counts instead of looking at the clock, which goes on while a computer sleeps.
  setInterval(() => {
    if (!parentIsAlive()) end("Python has stopped, so Next.js stops too.");
    const now = Atomics.load(beats, 0);
    missed = now === last ? missed + 1 : 0;
    last = now;
    if (missed >= timeout) end(`Next.js did not react for ${timeout} seconds.`);
  }, 1000);
}
