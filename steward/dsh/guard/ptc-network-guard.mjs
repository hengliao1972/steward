// Preloaded (--import) into the PTC run_code Node runtime. Together with
// `--permission --allow-fs-read=<dsh dir> --allow-fs-read=<workspace>` it keeps the robot's
// programs inside the Ego boundary: no filesystem reads outside the runtime itself and its
// workspace (Node permission model), no child processes, and no network modules / fetch while
// a model program is being evaluated.
//
// The Node permission model does not cover sockets, so network access is denied here. The deny
// rules are ARMED only for the duration of one model program (persistent-process.js calls
// `globalThis.__ptcGuard.arm()` before `repl.eval` and `.disarm()` when it settles), because the
// runtime's own inherited control channel is a net.Socket too. Builtin network modules are
// refused at module resolution (both `require` and `import`), the global fetch / WebSocket /
// EventSource are wrapped, and `process.getBuiltinModule` is wrapped because it bypasses module
// hooks.
import { registerHooks } from 'node:module';

const NETWORK_MODULE = /^(node:)?(http|https|http2|net|tls|dgram|dns|undici|ws)(\/|$)/;

let armed = false;

const refuse = (what) => {
  throw new Error(`PTC sandbox: network access (${what}) is disabled in robot programs`);
};

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (armed && NETWORK_MODULE.test(specifier)) refuse(specifier);
    return nextResolve(specifier, context);
  },
});

for (const name of ['fetch', 'WebSocket', 'EventSource']) {
  const original = globalThis[name];
  if (typeof original !== 'function') continue;
  try {
    Object.defineProperty(globalThis, name, {
      value: function (...args) {
        if (armed) refuse(name);
        return original.apply(this, args);
      },
      configurable: true,
      writable: true,
    });
  } catch {
    // not patchable on this Node version
  }
}

const proc = globalThis.process;
if (proc && typeof proc.getBuiltinModule === 'function') {
  const original = proc.getBuiltinModule.bind(proc);
  proc.getBuiltinModule = (name, ...rest) => {
    if (armed && NETWORK_MODULE.test(String(name))) refuse(String(name));
    return original(name, ...rest);
  };
}

globalThis.__ptcGuard = {
  arm() { armed = true; },
  disarm() { armed = false; },
};
