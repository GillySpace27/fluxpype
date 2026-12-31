=head1 NAME

gen_fluxon_tflow - Transonic (Parker) solar wind solution for a given fluxon

=head1 SYNOPSIS

    use gen_fluxon_tflow qw(gen_fluxon_tflow);
    my ($r_vr_scaled, $r_fr_scaled, $theta, $phi) = gen_fluxon_tflow($fluxon, { temperature => 2e6 });

=head1 DESCRIPTION

Isothermal, steady flow along a flux tube of area A(r) obeys the energy equation

    M^2/2 - ln M - 1/2 = H(r) - H(rc),    H(r) = ln A(r) + G/r,    M = v/cs,    G = g0 r0 / cs^2  (r in solar radii)

The wind that is slow at the Sun and fast far away passes M = 1 at rc, the lowest point of H. If H has several minima, only
the lowest one works: a flow that is sonic at a higher one has no real speed near the lowest. The equation is solved directly at each
radius, on the slow branch inside rc and the fast branch outside it, so nothing is integrated through the singularity at
v = cs.

ln A is interpolated in ln r between the fluxon's vertices with a monotone cubic (PCHIP). Its slope has to be continuous: with
straight lines the lowest H can fall on a corner at a vertex, and the speed then has an infinite slope at rc.

There is no solution, and gen_fluxon_tflow returns undef, if the lowest H is at either end of the fluxon (the sonic point is not
on it), if an area is not positive, or if the radius does not increase all the way out.

=head1 OPTIONS

=over 4

=item * temperature: coronal temperature in K. Default 2e6, a sound speed of 181.7 km/s.

=item * steps: number of radial steps in the returned profile. Default 500.

=back

=cut

package gen_fluxon_tflow;
use strict;
use warnings;
use Exporter qw(import);
our @EXPORT_OK = qw(gen_fluxon_tflow parker_wind sound_speed);

use local::lib;
use PDL;
use PDL::NiceSlice;
use PDL::ImageND;    # convolveND

use constant { G0 => 280, R0 => 696e6, DEFAULT_TEMPERATURE => 2e6 };    # m/s^2, m, K
use constant SAMPLES => 32;    # per segment, to find which dip of H is the lowest

=head2 sound_speed($temperature)

Isothermal sound speed in km/s of fully ionized hydrogen (mean molecular weight 0.5). Dies unless the temperature is a positive number.

=cut

sub sound_speed {
    my $temperature = shift // DEFAULT_TEMPERATURE;
    die "wind temperature must be a positive number of kelvin, not '$temperature'\n"
        unless $temperature =~ /^\s*\+?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?\s*$/ && $temperature > 0;
    return sqrt(1.381e-23 * $temperature / 0.5 / 1.673e-27) / 1e3;
}

# Slopes of the monotone cubic through ($x, $y): Fritsch and Butland's weighted harmonic mean inside, one-sided at the ends, as in
# SciPy's PchipInterpolator.
sub _pchip_slopes {
    my ($x, $y) = @_;
    my $h = $x(1:-1) - $x(0:-2);
    my $d = ($y(1:-1) - $y(0:-2)) / $h;
    return $d((0)) * ones(2) if $x->nelem == 2;
    my ($h0, $h1, $d0, $d1) = ($h(0:-2), $h(1:-1), $d(0:-2), $d(1:-1));
    my ($w0, $w1) = (2 * $h1 + $h0, $h1 + 2 * $h0);
    my $inner = zeroes($h0);    # flat where the slope changes sign
    my $k = which($d0 * $d1 > 0);
    $inner->index($k) .= (($w0 + $w1) / ($w0 / $d0 + $w1 / $d1))->index($k);
    my $end = sub {
        my ($ha, $hb, $da, $db) = @_;
        my $s = ((2 * $ha + $hb) * $da - $ha * $db) / ($ha + $hb);
        return $s * $da <= 0 ? 0 : $da * $db <= 0 && abs($s) > 3 * abs($da) ? 3 * $da : $s;
    };
    return pdl(&$end(map { $_->sclr } $h(0), $h(1), $d(0), $d(1)))->append($inner)
        ->append(&$end(map { $_->sclr } $h(-1), $h(-2), $d(-1), $d(-2)));
}

# Segment $i of that cubic as plain numbers: its start, its width, and the coefficients of t, t^2 and t^3
sub _pchip_cubic {
    my ($x, $y, $s, $i) = @_;
    my $h = $x->at($i + 1) - $x->at($i);
    my ($dy, $s0, $s1) = ($y->at($i + 1) - $y->at($i), $h * $s->at($i), $h * $s->at($i + 1));
    return ($x->at($i), $h, $s0, 3 * $dy - 2 * $s0 - $s1, $s0 + $s1 - 2 * $dy);
}

# Value and slope at $at of the cubic through ($x, $y) with slopes $s
sub _pchip {
    my ($x, $y, $s, $at) = @_;
    my $i = ($at->vsearch_bin_inclusive($x))->clip(0, $x->nelem - 2);
    my $h = $x->index($i + 1) - $x->index($i);
    my $t = ($at - $x->index($i)) / $h;
    my ($y0, $dy, $s0, $s1) = ($y->index($i), $y->index($i + 1) - $y->index($i), $h * $s->index($i), $h * $s->index($i + 1));
    my ($a, $b) = (3 * $dy - 2 * $s0 - $s1, $s0 + $s1 - 2 * $dy);
    return ($y0 + $t * ($s0 + $t * ($a + $t * $b)), ($s0 + $t * (2 * $a + $t * 3 * $b)) / $h);
}

=head2 parker_wind($r, $fr, $cs, $steps)

Solve the wind on a tube with expansion factor $fr (area / r^2, any scale) at radii $r (solar radii), for sound speed $cs (km/s).
Returns ($radius, $speed in km/s, $critical_radius) on $steps + 1 even radii, or an empty list if there is no solution.

=cut

sub parker_wind {
    my ($r, $fr, $cs, $steps) = @_;
    return unless $r->nelem > 1 && all(isfinite($r) & isfinite($fr)) && all($r > 0) && all($fr > 0) && all($r(1:-1) > $r(0:-2));

    my $G    = G0 * R0 / ($cs * 1e3)**2;
    my $ln_r = log($r);
    my $ln_A = log($fr) + 2 * $ln_r;

    my $slope = _pchip_slopes($ln_r, $ln_A);

    # The lowest H: sample each segment, then bisect for dH/d(ln r) = 0 next to the lowest sample
    my $fraction = sequence(SAMPLES) / SAMPLES;
    my $try = ($ln_r(0:-2)->dummy(0) + $fraction * ($ln_r(1:-1) - $ln_r(0:-2))->dummy(0))->flat->append($ln_r(-1));
    my ($ln_A_try) = _pchip($ln_r, $ln_A, $slope, $try);
    my $best = ($ln_A_try + $G * exp(-$try))->minimum_ind->sclr;
    return if $best == 0 || $best == $try->nelem - 1;    # sonic point not on the fluxon
    my ($lo, $hi) = ($try->at($best - 1), $try->at($best + 1));
    # Plain numbers here: a PDL call on one value costs as much as on a whole profile. The bracket spans at most two segments.
    my $first = int(($best - 1) / SAMPLES);
    my @segment = map { [ _pchip_cubic($ln_r, $ln_A, $slope, $_) ] } $first .. int($best / SAMPLES);
    my $mid;
    for (1 .. 60) {
        $mid = ($lo + $hi) / 2;
        last if $mid == $lo || $mid == $hi;    # as close as doubles get
        my ($x0, $h, $s0, $a, $b) = @{ $segment[ @segment > 1 && $mid >= $segment[1][0] ? 1 : 0 ] };
        my $t = ($mid - $x0) / $h;
        if (($s0 + $t * (2 * $a + $t * 3 * $b)) / $h > $G * exp(-$mid)) { $hi = $mid } else { $lo = $mid }
    }
    my $rc = exp($mid);
    my ($ln_A_c) = _pchip($ln_r, $ln_A, $slope, pdl([$mid]));

    my $radius = ($r->at(0) + sequence($steps + 1) * (($r->at(-1) - $r->at(0)) / $steps))->clip($r->at(0), $r->at(-1));
    my ($ln_A_out) = _pchip($ln_r, $ln_A, $slope, log($radius));
    my $q = ($ln_A_out + $G / $radius - $ln_A_c->at(0) - $G / $rc)->clip(0);

    # Newton's method. Both functions are convex and both starts lie on the far side of the root, so the steps only move towards it.
    my $mach = ones($radius);
    my $slow = which(($radius < $rc) & ($q > 0));
    my $fast = which(($radius > $rc) & ($q > 0));
    if ($slow->nelem) {                                # u = -ln M:  exp(-2u)/2 + u - 1/2 = q
        my $qs = $q->index($slow);
        my $u  = $qs + sqrt($qs);
        for (1 .. 60) {
            my $step = (exp(-2 * $u) / 2 + $u - 0.5 - $qs) / (1 - exp(-2 * $u));
            $u = $u - $step;
            last if all(abs($step) <= 1e-14 * $u);
        }
        $mach->index($slow) .= exp(-$u);
    }
    if ($fast->nelem) {                                # M^2/2 - ln M - 1/2 = q
        my $qf = $q->index($fast);
        my $m  = 1 + sqrt(2 * $qf);
        for (1 .. 60) {
            my $step = ($m**2 / 2 - log($m) - 0.5 - $qf) / ($m - 1 / $m);
            $m = $m - $step;
            last if all(abs($step) <= 1e-14 * $m);
        }
        $mach->index($fast) .= $m;
    }
    my $speed = $cs * $mach;
    return unless all(isfinite($speed));
    return ($radius, $speed, $rc);
}

=head2 gen_fluxon_tflow($fluxon, \%options)

Returns (radius and speed, 2 x steps+1), (vertex radius and expansion factor, vertices x 2), and theta and phi of the vertices.
Radii are in solar radii and speeds in km/s. Returns undef for a plasmoid, for a fluxon that is not open at exactly one end, and where there is no
transonic solution.

=cut

sub gen_fluxon_tflow {
    my ($fluxon, $opt) = @_;
    my $start_open = ($fluxon->{fc_start}->{label} == -1);
    my $end_open   = ($fluxon->{fc_end}->{label} == -2);
    return undef if $fluxon->{plasmoid} || ($start_open + $end_open != 1);

    # Vertex positions and areas, from the Sun outwards
    my $xyz  = $fluxon->dump_vecs;
    my $area = pdl(map { $_->{A} } $fluxon->vertices);
    if ($start_open) {
        $xyz  = $xyz(:, -1:0:-1)->sever;
        $area = $area(-1:0:-1)->sever;
        $area(0:-2) .= $area(1:-1)->copy;
    }
    my ($x, $y, $z) = map { $xyz(($_), :)->flat } 0 .. 2;
    my $r_vertex = sqrt($x**2 + $y**2 + $z**2);
    my $r = 0.5 * ($r_vertex + $r_vertex(1:-1)->append($r_vertex(-1)));    # where the areas are: half way to the next vertex

    # Get rid of end anomalies
    $area(0)  .= $area(1);
    $area(-1) .= $area(-2);

    # Expansion factor, smoothed slightly to remove numerical issues
    my $fr = $area / $area((1)) * $r((1))**2 / $r**2;
    $fr = $fr->convolveND(pdl(1, 2, 3, 2, 1) / 9, { bound => 'e' });

    my ($radius, $speed) = parker_wind($r, $fr, sound_speed($opt->{temperature}), $opt->{steps} // 500);
    return undef unless defined $speed;
    return (cat($radius, $speed)->transpose, cat($r_vertex, $fr), acos($z / $r_vertex), atan2($y, $x));
}
1;
__END__
