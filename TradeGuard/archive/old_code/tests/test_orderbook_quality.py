from datetime import timedelta
import pytest
from backend.patterns.quality import assess
from test_patterns import frame, CONFIG


def book_frame(frame, *, live=True, flow_offset=0, book_offset=0, **book_changes):
    now=frame.timestamp+timedelta(minutes=5)
    book=frame.flow.book.model_copy(update={'timestamp':now+timedelta(seconds=book_offset),**book_changes})
    flow=frame.flow.model_copy(update={'timestamp':now+timedelta(seconds=flow_offset),'book':book})
    return frame.model_copy(update={'flow':flow,'live_book_as_of':now if live else None})


@pytest.mark.parametrize('book_offset',[0,1])
def test_live_book_newer_than_candle_or_local_clock_is_usable(frame,book_offset):
    q=assess(book_frame(frame,book_offset=book_offset),CONFIG)
    assert q.sources['orderbook']=='READY'


@pytest.mark.parametrize('future_source',['book','flow'])
def test_replay_rejects_future_evidence_even_when_labelled_live(frame,future_source):
    future=frame.timestamp+timedelta(seconds=1)
    book=frame.flow.book.model_copy(update={'timestamp':future if future_source=='book' else frame.timestamp})
    flow=frame.flow.model_copy(update={'timestamp':future if future_source=='flow' else frame.timestamp,'book':book})
    q=assess(frame.model_copy(update={'flow':flow}),CONFIG)
    assert q.sources['orderbook']=='FUTURE'
    if future_source=='flow':assert q.sources['order_flow']=='FUTURE'


@pytest.mark.parametrize('offsets',[{'book_offset':-121},{'flow_offset':-121}])
def test_live_staleness_uses_live_evaluation_time(frame,offsets):
    assert assess(book_frame(frame,**offsets),CONFIG).sources['orderbook']=='STALE'


@pytest.mark.parametrize('changes,reason',[
    ({'valid':False},'UNAVAILABLE'),
    ({'data_quality':'STALE'},'STALE'),
    ({'data_quality':'UNAVAILABLE'},'UNAVAILABLE'),
    ({'windows':[]},'PARTIAL'),
    ({'timestamp':None},'UNAVAILABLE'),
])
def test_live_invalid_disconnected_missing_or_incomplete_book(frame,changes,reason):
    assert assess(book_frame(frame,**changes),CONFIG).sources['orderbook']==reason


def test_partial_depth_and_existing_valid_book(frame):
    partial=frame.flow.book.windows[0].model_copy(update={'complete':False})
    assert assess(book_frame(frame,windows=[partial]),CONFIG).sources['orderbook']=='PARTIAL'
    assert assess(frame,CONFIG).sources['orderbook']=='READY'
    assert assess(book_frame(frame),CONFIG).sources['order_flow']=='FUTURE'
