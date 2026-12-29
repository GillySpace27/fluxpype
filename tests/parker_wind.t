# The Parker wind solver, without FLUX: perl -Ifluxpype/science tests/parker_wind.t
use strict; use warnings;
use Test::More;
use PDL; use PDL::NiceSlice;
use gen_fluxon_tflow qw(gen_fluxon_tflow parker_wind sound_speed);

# Energy equation, the right branch on each side of the critical point, and no jump through it
sub check_wind {
    my ($name, $r, $fr, $cs, $steps) = @_;
    my ($x, $v, $rc) = parker_wind($r, $fr, $cs, $steps);
    ok(defined $v, "$name: solved") or return;
    my $G = 280 * 696e6 / ($cs * 1e3)**2;
    my $slopes = gen_fluxon_tflow::_pchip_slopes(log($r), log($fr) + 2 * log($r));
    my $H = sub { (gen_fluxon_tflow::_pchip(log($r), log($fr) + 2 * log($r), $slopes, log($_[0])))[0] + $G / $_[0] };
    my $m = $v / $cs;
    my $err = $m**2 / 2 - log($m) - 0.5 - &$H($x) + &$H(pdl($rc));
    cmp_ok(abs($err)->max, '<', 1e-10, "$name: energy equation holds at every radius");
    ok(all($m->where($x < $rc) < 1) && all($m->where($x > $rc) > 1), "$name: slow inside, fast outside");
    return ($x, $v, $rc);
}

is(sprintf('%.1f', sound_speed()),    '181.7', 'default is 2 MK');
is(sprintf('%.1f', sound_speed(1e6)), '128.5', '1 MK');
for my $bad ('hot', '', 0, -1, 'nan') { ok(!eval { sound_speed($bad); 1 }, "temperature '$bad' is refused") }

# Radial flow: the critical radius is known, G/2
my $radial = exp(sequence(40) / 39 * log(215 / 1.05)) * 1.05;
for my $T (1e6, 2e6) {
    my $cs = sound_speed($T);
    my ($x, $v, $rc) = check_wind("radial $T K", $radial, ones(40), $cs, 20000);
    my $want = 280 * 696e6 / ($cs * 1e3)**2 / 2;
    cmp_ok(abs($rc / $want - 1), '<', 1e-12, "radial $T K: critical radius");
    cmp_ok(max(abs($v(1:-1) - $v(0:-2))), '<', 2, "radial $T K: speed is continuous");
    # dv/dr at the critical point is 2 cs^3 / GM for radial flow
    my $k = which($x > $rc)->at(0);
    my $slope = ($v->at($k + 20) - $v->at($k - 21)) / ($x->at($k + 20) - $x->at($k - 21));
    cmp_ok(abs($slope / ($cs / $want) - 1), '<', 0.02, "radial $T K: slope at the critical point");
}

# A tube that opens fast at 1.6 has two minima of H. The sonic point is the lower one, whichever side it is on.
for my $case ([ 1.0, 'inner' ], [ 0.3, 'outer' ]) {
    my ($a, $which) = @$case;
    my $r  = exp(sequence(400) / 399 * log(215 / 1.05)) * 1.05;
    my $fr = exp($a * (1 + tanh(($r - 1.6) / 0.1)));
    my $cs = sound_speed();
    my $H  = log($fr) + 2 * log($r) + 280 * 696e6 / ($cs * 1e3)**2 / $r;
    my $minima = which(($H(1:-2) < $H(0:-3)) & ($H(1:-2) < $H(2:-1))) + 1;
    cmp_ok($minima->nelem, '>', 1, "$which: the profile has several critical points");
    my ($x, $v, $rc) = check_wind("$which critical point", $r, $fr, $cs, 20000);
    cmp_ok(abs($rc / $r->at($H->minimum_ind->sclr) - 1), '<', 0.02, "$which: the lowest one is used");
    is($which, $rc < 1.6 ? 'inner' : 'outer', "$which: on the expected side");
    my (undef, $fine) = parker_wind($r, $fr, $cs, 80000);
    my ($jump, $jump_fine) = map { max(abs($_->slice('1:-1') - $_->slice('0:-2'))) } $v, $fine;
    cmp_ok($jump_fine / $jump, '<', 0.3, "$which: speed is continuous (4x finer steps, 4x smaller changes)");
}

# The interpolation is SciPy's PchipInterpolator; values from SciPy 1.18.1
{
    my ($x, $y, $at) = (pdl(0, 1, 2.5, 3, 5), pdl(0, 2, 3, 2.5, 7), pdl(0, 0.4, 1.7, 2.6, 4, 5));
    my ($value, $slope) = gen_fluxon_tflow::_pchip($x, $y, gen_fluxon_tflow::_pchip_slopes($x, $y), $at);
    cmp_ok(max(abs($value - pdl(0, 0.969489655172414, 2.65605108556833, 2.948, 3.5375, 7))), '<', 1e-12, 'PCHIP values');
    cmp_ok(max(abs($slope - pdl(2.53333333333333, 2.24496551724138, 0.774865900383142, -0.960000000000001, 2.1625, 4.85))), '<', 1e-12, 'PCHIP slopes');
}

# No solution, never a zero
my $cs = sound_speed();
my @none = (
    [ 'starts outside the critical point', $radial + 4, ones(40) ],
    [ 'ends inside it', 1 + sequence(10) / 10, ones(10) ],
    [ 'zero area', $radial, ones(40) - (sequence(40) == 7) ],
    [ 'radius turns back', $radial * (1 - 0.5 * (sequence(40) == 7)), ones(40) ],
);
for (@none) { my ($name, @in) = @$_; is(scalar(my @got = parker_wind(@in, $cs, 500)), 0, "no solution: $name") }

# The whole fluxon: a tube gives the same wind whichever end is open
{ package Tube; sub dump_vecs { $_[0]{xyz}->copy } sub vertices { map { { A => $_ } } @{ $_[0]{A} } } }
my @A = map { $_**2 } list($radial);
my $xyz = cat($radial * 0.6, $radial * 0, $radial * 0.8)->transpose;
my $out = bless { fc_start => { label => 0 }, fc_end => { label => -2 }, xyz => $xyz, A => \@A }, 'Tube';
my @back = reverse @A;    # a vertex's area belongs to the segment after it
@back = (@back[1 .. $#back], 0);
my $in  = bless { fc_start => { label => -1 }, fc_end => { label => 0 }, xyz => $xyz(:, -1:0:-1)->sever, A => [ @back ] }, 'Tube';
my ($rv, $fr, $theta, $phi) = gen_fluxon_tflow($out);
is(join(',', $rv->dims, $fr->dims, $theta->dims, $phi->dims), '2,501,40,2,40,40', 'shapes');
my ($rv_in) = gen_fluxon_tflow($in);
cmp_ok(max(abs($rv - $rv_in)), '<', 1e-9, 'open at the start or at the end: the same wind');
my $closed = bless { %$out, fc_end => { label => 0 } }, 'Tube';
ok(!defined((gen_fluxon_tflow($closed))[0]), 'a closed fluxon has no wind');

done_testing;
