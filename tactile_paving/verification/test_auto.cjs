// Deterministic protocol tests: no camera, network, GPU, or actual speech required.
const fs = require('fs');
const vm = require('vm');
const assert = require('assert/strict');
const path = require('path');
const source = fs.readFileSync(path.join(__dirname, '../payload/web/tactile.js'), 'utf8');

function deferred() {
  let resolve, reject;
  const promise = new Promise((ok, fail) => { resolve = ok; reject = fail; });
  return {promise, resolve, reject};
}

function harness() {
  let perf = 1000, wall = 100000, uuid = 0;
  const nodes = new Map(), intervals = [], blobs = [], draws = [], images = [], commands = [], speech = [];
  const classes = new Set(), globalEvents = {};
  function element(id) {
    if (!nodes.has(id)) nodes.set(id, {id, hidden: true, textContent: '', children: [], events: {},
      focus() {}, addEventListener(k, f) { this.events[k] = f; },
      appendChild(n) {
        if (n.parentNode) n.parentNode.children = n.parentNode.children.filter(x => x !== n);
        this.children.push(n); n.parentNode = this;
      },
      insertBefore(n, anchor) {
        if (n.parentNode) n.parentNode.children = n.parentNode.children.filter(x => x !== n);
        const at = this.children.indexOf(anchor);
        this.children.splice(at < 0 ? this.children.length : at, 0, n); n.parentNode = this;
      }});
    return nodes.get(id);
  }
  const body = element('body');
  body.classList = {add: c => classes.add(c), remove: (...c) => c.forEach(x => classes.delete(x))};
  element('original-stage-parent').appendChild(element('#stage'));
  const canvas = {width: 0, height: 0,
    getContext() { return {drawImage(...args) { draws.push(args); }}; },
    toBlob(callback, type, quality) { blobs.push({callback, type, quality}); }};
  const document = {body, hidden: false, events: {}, querySelector: element,
    createComment: () => element('camera-anchor'), createElement: tag => {
      assert.equal(tag, 'canvas'); return canvas;
    }, addEventListener(k, f) { this.events[k] = f; }};
  const socket = {readyState: 1, bufferedAmount: 0, frames: [],
    send(frame) { this.frames.push(frame); }};
  const S = {running: true, mode: 'phone', ws: socket, wsOk: true,
    prev: false, saver: true, pending: [], lastWarns: []};
  class FakeImage {
    set src(value) { images.push(value); if (this.onload) this.onload(); }
  }
  const context = {window: {}, document, S,
    performance: {now: () => perf}, Date: {now: () => wall},
    crypto: {randomUUID: () => `session-${++uuid}`}, Image: FakeImage,
    speech: {dropTactile() {}, stop() {}, unlock() {}, push: (kind, text, priority, hooks) => speech.push({kind, text, priority, hooks})},
    say: text => speech.push({kind: 'ui', text}), openSheet() {}, wake() {}, applySettings() {}, save() {},
    start: async () => { S.running = true; }, setGo() {}, calmView() {}, notice() {},
    sendCmd: command => { if(S.ws && S.ws.readyState===1)commands.push(command);else S.pending.push(command); },
    setInterval: (f, ms) => { intervals.push(f); return intervals.length; }, addEventListener: (name, fn) => { globalEvents[name] = fn; }};
  context.stop = () => { context.window.SayEyeTactile.stop(); S.running = false; };
  vm.createContext(context); vm.runInContext(source, context);
  const mode = context.window.SayEyeTactile;
  const video = element('#cam');
  Object.assign(video, {hidden: false, videoWidth: 1280, videoHeight: 720, readyState: 2});
  const h = {mode, S, socket, video, canvas, blobs, draws, images, commands, speech, speechApi: context.speech, context, element, document, globalEvents,
    advance(ms) { perf += ms; wall += ms; }, tick() { intervals.forEach(f => f()); },
    capture() { mode.sendFrame(video); },
    async encode(blob = {arrayBuffer: async () => new Uint8Array([1, 2, 3]).buffer}) {
      assert(blobs.length, 'expected pending JPEG callback');
      return blobs.shift().callback(blob);
    },
    cap(index = socket.frames.length - 1) { return new DataView(socket.frames[index]).getFloat64(4, false); },
    session() { return `session-${uuid}`; },
    control(state) { mode.handle({session: h.session(), control: true, state, text: state}); },
    reply(overrides = {}) {
      mode.handle({session: h.session(), capture_ms: h.cap(), state: 'approach', direction: 'left', text: 'LEFT',
        processing_ms: 40, W: 960, H: 540, mask_png: 'data:image/png;base64,TEST', target: [.2, .8], ...overrides});
    },
    async start() { await mode.begin(); h.control('searching'); h.advance(500); },
    overlayCalls() {
      const calls = [];
      const ctx = new Proxy({}, {get: (obj, key) => (...args) => calls.push([key, ...args]), set: () => true});
      mode.draw(null, ctx, {width: 480, height: 270}); return calls;
    }};
  return h;
}

async function replyAction(h,action='turn_left',age=200){
 h.capture();await h.encode();h.advance(age);
 h.reply({action,text:action==='forward_step'?'FORWARD ONCE':'TURN ONCE'});
}
function newSocket(){return {readyState:1,bufferedAmount:0,frames:[],send(frame){this.frames.push(frame);}};}
const tests=[];function test(name,fn){tests.push({name,fn});}

test('one start automatically repeats three direction cycles with no audio callbacks or controls',async()=>{
 const h=harness();await h.start();
 for(const action of ['turn_left','forward_step','turn_right']){
  const before=h.socket.frames.length;await replyAction(h,action);
  assert.equal(h.socket.frames.length,before+1);
  assert(!h.speech.at(-1).hooks,'automatic cycle must not await speech hooks');
  h.advance(2999);h.tick();h.capture();assert.equal(h.blobs.length,0);
  h.advance(1);h.tick();
 }
 assert.equal(h.commands.filter(c=>c.action==='start').length,1);
 assert.equal(h.commands.filter(c=>c.action==='pause').length,0);
 h.capture();assert.equal(h.blobs.length,1,'fourth cycle is ready automatically');
});

test('speech push failure never pauses or blocks the next capture',async()=>{
 const h=harness();h.speechApi.push=()=>{throw Error('no audio');};await h.start();await replyAction(h);
 h.advance(3000);h.tick();h.capture();assert.equal(h.blobs.length,1);
 assert(!h.commands.some(c=>c.action==='pause'));
});

test('no frame is sent until mode ACK plus500ms, and at most one frame is outstanding',async()=>{
 const h=harness();await h.mode.begin();h.capture();assert.equal(h.blobs.length,0);
 h.control('searching');h.advance(499);h.capture();assert.equal(h.blobs.length,0);
 h.advance(1);h.capture();await h.encode();h.advance(7000);h.capture();assert.equal(h.blobs.length,0);
 assert.equal(h.socket.frames.length,1);
});

test('search repeats at1s and near check repeats at500ms without movement completion controls',async()=>{
 const h=harness();await h.start();h.capture();await h.encode();h.advance(200);
 h.reply({state:'searching',action:null,text:'SEARCH'});
 h.advance(999);h.capture();assert.equal(h.blobs.length,0);
 h.advance(1);h.capture();await h.encode();h.advance(200);
 h.reply({state:'near_check',action:null,text:'NEAR CHECK'});
 h.advance(499);h.capture();assert.equal(h.blobs.length,0);
 h.advance(1);h.capture();assert.equal(h.blobs.length,1);await h.encode();h.advance(200);
 h.reply({state:'near',action:null,text:'NEAR'});assert(!h.element('#tactileConfirm').hidden);
 h.element('#tactileConfirm').events.click();assert.equal(h.commands.at(-1).action,'confirm');
 assert(!h.commands.some(c=>c.action==='pause'));
});

test('stale response is discarded then a fresh frame is requested automatically',async()=>{
 const h=harness();await h.start();await replyAction(h,'turn_left',3500);
 assert(!h.overlayCalls().some(x=>x[0]==='drawImage'));
 assert.notEqual(h.element('#tactileText').textContent,'TURN ONCE');
 h.advance(500);h.tick();h.capture();assert.equal(h.blobs.length,1);
 assert.equal(h.commands.filter(c=>c.action==='start').length,1);assert(!h.commands.some(c=>c.action==='pause'));
});

test('response timeout creates new session and accepts only its fresh ACK/result',async()=>{
 const h=harness();await h.start();h.capture();await h.encode();const old=h.session(),oldCap=h.cap();
 h.advance(8001);h.tick();assert.notEqual(h.session(),old);
 assert.equal(h.commands.at(-1).action,'start');assert(!h.commands.some(c=>c.action==='pause'));
 h.mode.handle({session:old,control:true,state:'searching'});h.capture();assert.equal(h.blobs.length,0);
 h.control('searching');h.advance(500);h.capture();await h.encode();
 const waiting=h.element('#tactileText').textContent;
 h.mode.handle({session:old,capture_ms:oldCap,state:'approach',action:'turn_left',text:'OLD'});
 assert.equal(h.element('#tactileText').textContent,waiting);
 h.advance(200);h.reply({state:'approach',action:'turn_right',text:'FRESH'});
 assert.equal(h.element('#tactileText').textContent,'FRESH');
});

test('missing mode ACK retries automatically but never submits an unacknowledged frame',async()=>{
 const h=harness();await h.mode.begin();const old=h.session();h.advance(8001);h.tick();
 assert.notEqual(h.session(),old);assert.equal(h.commands.filter(c=>c.action==='start').length,2);
 h.capture();assert.equal(h.blobs.length,0);h.control('searching');h.advance(500);h.capture();assert.equal(h.blobs.length,1);
});

test('disconnect keeps camera and selection, queues one fresh start, and resumes on reconnect ACK',async()=>{
 const h=harness();await h.start();h.capture();await h.encode();const old=h.session();
 h.S.pending.push({type:'profile',height:170},{type:'tactile',action:'start',session:'obsolete'});
 h.socket.readyState=3;h.S.wsOk=false;h.mode.connectionLost();
 assert(h.mode.selected());assert(h.S.running);assert.notEqual(h.session(),old);
 assert.equal(h.S.pending.filter(x=>x.type==='tactile').length,1);
 h.mode.connectionLost();assert.equal(h.S.pending.filter(x=>x.type==='tactile').length,1);
 assert(h.S.pending.some(x=>x.type==='profile'));
 const socket=newSocket();h.S.ws=socket;h.S.wsOk=true;
 const queue=h.S.pending.splice(0);for(const message of queue)h.commands.push(message);
 assert.equal(queue.filter(x=>x.type==='tactile'&&x.action==='start').length,1);
 h.control('searching');h.advance(500);h.capture();await h.encode();assert.equal(socket.frames.length,1);
});

test('hidden suspends results/captures and foreground automatically starts a new session',async()=>{
 const h=harness();await h.start();h.capture();await h.encode();const old=h.session(),cap=h.cap();
 h.document.hidden=true;h.document.events.visibilitychange();const hidden=h.element('#tactileText').textContent;
 h.mode.handle({session:old,capture_ms:cap,state:'approach',action:'turn_left',text:'HIDDEN RESULT'});
 assert.equal(h.element('#tactileText').textContent,hidden);
 const n=h.commands.length;h.advance(20000);h.tick();h.capture();assert.equal(h.commands.length,n);assert.equal(h.blobs.length,0);
 h.control('paused');assert.equal(h.element('#tactileText').textContent,hidden);
 h.document.hidden=false;h.document.events.visibilitychange();assert.notEqual(h.session(),old);
 assert.equal(h.commands.at(-1).action,'start');h.control('searching');h.advance(500);h.capture();assert.equal(h.blobs.length,1);
});

test('explicit user stop prevents automatic foreground/reconnect/timeout resumption',async()=>{
 const h=harness();await h.start();h.document.hidden=true;h.document.events.visibilitychange();
 h.element('#tactileStop').events.click();const reason=h.element('#tactileText').textContent;
 h.control('paused');assert.equal(h.element('#tactileText').textContent,reason);
 const n=h.commands.length;h.document.hidden=false;h.document.events.visibilitychange();h.globalEvents.pageshow();
 h.socket.readyState=3;h.mode.connectionLost();h.advance(20000);h.tick();h.capture();
 assert.equal(h.commands.length,n);assert.equal(h.blobs.length,0);assert.equal(h.S.pending.filter(x=>x.action==='start').length,0);
 assert.equal(h.element('#tactileText').textContent,reason);
});

test('hard model error remains paused with its cause and does not auto retry',async()=>{
 const h=harness();await h.start();h.mode.handle({session:h.session(),control:true,state:'error',text:'MODEL ERROR'});
 const n=h.commands.length;h.control('paused');assert.equal(h.element('#tactileText').textContent,'MODEL ERROR');
 h.advance(20000);h.tick();h.capture();assert.equal(h.commands.length,n);assert.equal(h.blobs.length,0);
});

test('wrong session/capture and duplicate responses cannot release a newer flight',async()=>{
 const h=harness();await h.start();h.capture();await h.encode();const cap=h.cap();
 h.reply({session:'wrong'});h.reply({capture_ms:cap+1});h.advance(1000);h.capture();assert.equal(h.blobs.length,0);
 h.reply({state:'lost',action:null,text:'LOST'});h.advance(1000);h.capture();await h.encode();
 h.reply({capture_ms:cap});h.advance(1000);h.capture();assert.equal(h.blobs.length,0);
});

test('suspend invalidates delayed JPEG so foreground never sends the old captured frame',async()=>{
 const h=harness();await h.start();h.capture();h.globalEvents.pagehide();await h.encode();assert.equal(h.socket.frames.length,0);
 h.globalEvents.pageshow();h.control('searching');h.advance(500);h.capture();await h.encode();assert.equal(h.socket.frames.length,1);
});

test('JPEG failure and busy socket recover without stopping the automatic mode',async()=>{
 const h=harness();await h.start();h.socket.bufferedAmount=12;h.capture();assert.equal(h.blobs.length,0);
 h.socket.bufferedAmount=0;h.capture();await h.encode(null);h.advance(499);h.capture();assert.equal(h.blobs.length,0);
 h.advance(1);h.capture();await h.encode();assert.equal(h.socket.frames.length,1);
 assert(!h.commands.some(x=>x.action==='pause'));
});

test('slow camera permission does not invalidate its own startup via automatic retry',async()=>{
 const h=harness(),gate=deferred();h.S.running=false;
 h.context.start=async()=>{
  const token=h.mode.frameToken();await gate.promise;
  if(token!==h.mode.frameToken())return;
  h.S.running=true;
 };
 const begin=h.mode.begin();h.advance(9000);h.tick();
 assert.equal(h.commands.filter(x=>x.action==='start').length,1,'permission wait must not renew the session');
 gate.resolve();await begin;assert(h.S.running);
 h.control('searching');h.advance(500);h.capture();assert.equal(h.blobs.length,1);
});

test('disconnect during camera permission preserves startup then performs one fresh handshake',async()=>{
 const h=harness(),gate=deferred();h.S.running=false;
 h.context.start=async()=>{
  const token=h.mode.frameToken();await gate.promise;
  if(token!==h.mode.frameToken())return;
  h.S.running=true;
 };
 const begin=h.mode.begin(),old=h.session(),token=h.mode.frameToken();
 h.socket.readyState=3;h.S.wsOk=false;h.mode.connectionLost();h.mode.connectionLost();
 assert.equal(h.mode.frameToken(),token);assert.equal(h.session(),old);
 assert.equal(h.S.pending.filter(x=>x.type==='tactile').length,1);
 const socket=newSocket();h.S.ws=socket;h.S.wsOk=true;
 for(const message of h.S.pending.splice(0))h.commands.push(message);
 h.control('searching');gate.resolve();await begin;
 assert(h.S.running);assert.notEqual(h.session(),old);
 assert.equal(h.commands.filter(x=>x.action==='start').length,3,'initial, reconnect flush, one deferred refresh');
 h.capture();assert.equal(h.blobs.length,0,'fresh session still requires its ACK');
 h.control('searching');h.advance(500);h.capture();await h.encode();assert.equal(socket.frames.length,1);
});

test('foreground before camera permission completes defers exactly one fresh session',async()=>{
 const h=harness(),gate=deferred();h.S.running=false;
 h.context.start=async()=>{
  const token=h.mode.frameToken();await gate.promise;
  if(token!==h.mode.frameToken())return;
  h.S.running=true;
 };
 const begin=h.mode.begin(),old=h.session(),token=h.mode.frameToken();
 h.document.hidden=true;h.document.events.visibilitychange();
 h.document.hidden=false;h.document.events.visibilitychange();h.globalEvents.pageshow();
 h.advance(9000);h.tick();
 assert.equal(h.mode.frameToken(),token);assert.equal(h.session(),old);
 gate.resolve();await begin;assert(h.S.running);assert.notEqual(h.session(),old);
 assert.equal(h.commands.filter(x=>x.action==='start').length,2);
 h.control('searching');h.advance(500);h.capture();assert.equal(h.blobs.length,1);
});

test('camera permission granted while hidden waits for foreground to resume snapshots',async()=>{
 const h=harness(),gate=deferred();h.S.running=false;
 h.context.start=async()=>{
  const token=h.mode.frameToken();await gate.promise;
  if(token!==h.mode.frameToken())return;
  h.S.running=true;
 };
 const begin=h.mode.begin(),old=h.session();
 h.document.hidden=true;h.document.events.visibilitychange();gate.resolve();await begin;
 assert(h.S.running);assert.equal(h.session(),old);
 h.advance(20000);h.tick();h.capture();assert.equal(h.blobs.length,0);
 h.document.hidden=false;h.document.events.visibilitychange();assert.notEqual(h.session(),old);
 h.control('searching');h.advance(500);h.capture();assert.equal(h.blobs.length,1);
});

(async()=>{for(const {name,fn} of tests){await fn();console.log('PASS: '+name);}console.log(tests.length+' automatic-cycle and recovery tests passed.');})().catch(e=>{console.error(e);process.exitCode=1;});
