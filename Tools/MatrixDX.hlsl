/* ====================================================================
   Copyright 2024-2026 Marc Tolkmitt

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
==================================================================== */

// MatrixDX.hlsl 0.2.0
// created on: 18.12.26
// last edit: 26.12.26
// 0.2.0: 'ToSigmoid' and 'DeriveSigmoid' with the temperature T as the value of the constants
//        ( asdouble( WertLo, WertHi ) ): 1 / ( 1 + e^( -x / T ) ) and s * ( 1 - s ) / T;
//        T = 1 ( default in 'MatrixDX' ) calculates as before, x / 1.0 is exact.
//
// The kernels of 'MatrixDX' ( Direct3D 12 compute shaders in 'double' ).
// Every entry point is compiled at build time with 'dxc.exe' of the Windows SDK
// to DXIL ( cs_6_0 ) and embedded as resource 'MatrixFFN.Tools.MatrixDX.<entry>.dxil'
// ( see 'MatrixFFN.csproj', target 'MatrixDX_Shader' ).
//
// Why DXIL and not 'D3DCompile' ( DXBC ): measured 18.12.26 on WARP, DXBC calculated
// 'double' with branches wrong ( 'ExpDouble' 6 of 4016 right ), DXIL bitwise like the CPU
// ( 'Claude-Journal/Claude-VS2026/MatrixFFN/Messungen/LAPTOP25_181226/DxProbe' ).
//
// Memory like 'double[ , ]': element [ x, y ] lies at x * sizeY + y.
// 'precise' on every result: the order of the CPU stays, no fused multiply-add.

cbuffer Konst : register( b0 )
{
    uint Anzahl;    // count of elements ( flat kernels )
    uint SizeX;     // X-size ( 'Transpose': of the source, 'Multiply': of the target )
    uint SizeY;     // Y-size ( 'Transpose': of the source, 'Multiply': of the target )
    uint Kante;     // 'Multiply': m1.sizeX == m2.sizeY
    uint WertLo;    // a 'double' value as two words ( asdouble( WertLo, WertHi ) )
    uint WertHi;
};

RWStructuredBuffer<double> A : register( u0 );
RWStructuredBuffer<double> B : register( u1 );
RWStructuredBuffer<double> Z : register( u2 );

#define ROOT "RootConstants( num32BitConstants = 6, b0 ), UAV( u0 ), UAV( u1 ), UAV( u2 )"

// flat index: 256 threads per group, at most 65535 groups in x, the rest in y
uint Flat( uint3 id )
{
    return ( id.y * 16776960u + id.x );
}

// exp( x ) like 'ExpDouble' of the SpeedUp ( C#: ( long )( kd +- 0.5 ), Taylor up to 13 ):
// HLSL has no 'exp' for 'double'. k without double -> int: rounding with 1.5 * 2^52,
// the whole number out of the bits, then truncation like ( long ).
double ExpDouble( double x )
{
    if ( x > 709.0L )
        return ( asdouble( 0u, 0x7FF00000u ) );
    if ( x < -708.0L )
        return ( 0.0L );
    precise double kd = x * 1.4426950408889634L;
    precise double t;
    if ( kd < 0.0L )
        t = kd - 0.5L;
    else
        t = kd + 0.5L;
    precise double m = t + 6755399441055744.0L;
    uint lo, hi;
    asuint( m, lo, hi );
    int k = ( int ) lo;
    precise double n = asdouble( lo, hi ) - 6755399441055744.0L;
    if ( t >= 0.0L )
    {
        if ( n > t )
        {
            k = k - 1;
            n = n - 1.0L;
        }
    }
    else
    {
        if ( n < t )
        {
            k = k + 1;
            n = n + 1.0L;
        }
    }
    precise double r = ( x - ( n * 0.693147180369123816490L ) ) - ( n * 1.90821492927058770002e-10L );
    precise double sum = 1.6059043836821613e-10L;
    sum = ( sum * r ) + 2.0876756987868099e-9L;
    sum = ( sum * r ) + 2.5052108385441720e-8L;
    sum = ( sum * r ) + 2.7557319223985893e-7L;
    sum = ( sum * r ) + 2.7557319223985888e-6L;
    sum = ( sum * r ) + 2.4801587301587302e-5L;
    sum = ( sum * r ) + 1.9841269841269841e-4L;
    sum = ( sum * r ) + 1.3888888888888889e-3L;
    sum = ( sum * r ) + 8.3333333333333332e-3L;
    sum = ( sum * r ) + 4.1666666666666664e-2L;
    sum = ( sum * r ) + 1.6666666666666666e-1L;
    sum = ( sum * r ) + 0.5L;
    sum = ( sum * r ) + 1.0L;
    sum = ( sum * r ) + 1.0L;
    precise double e = sum * asdouble( 0u, ( uint ) ( k + 1023 ) << 20 );
    return ( e );
}

// --------------------------------------------     the ADDS and SUBTRACTS

[RootSignature( ROOT )]
[numthreads( 256, 1, 1 )]
void AddScalar( uint3 id : SV_DispatchThreadID )
{
    uint i = Flat( id );
    if ( i < Anzahl )
    {
        precise double s = A[ i ] + asdouble( WertLo, WertHi );
        Z[ i ] = s;
    }
}

[RootSignature( ROOT )]
[numthreads( 256, 1, 1 )]
void SubtractScalar( uint3 id : SV_DispatchThreadID )
{
    uint i = Flat( id );
    if ( i < Anzahl )
    {
        precise double s = A[ i ] - asdouble( WertLo, WertHi );
        Z[ i ] = s;
    }
}

[RootSignature( ROOT )]
[numthreads( 256, 1, 1 )]
void AddMatrix( uint3 id : SV_DispatchThreadID )
{
    uint i = Flat( id );
    if ( i < Anzahl )
    {
        precise double s = A[ i ] + B[ i ];
        Z[ i ] = s;
    }
}

[RootSignature( ROOT )]
[numthreads( 256, 1, 1 )]
void SubtractMatrix( uint3 id : SV_DispatchThreadID )
{
    uint i = Flat( id );
    if ( i < Anzahl )
    {
        precise double s = A[ i ] - B[ i ];
        Z[ i ] = s;
    }
}

// --------------------------------------------     the TRANSPOSE

// source [ SizeX, SizeY ] -> target [ SizeY, SizeX ]: target[ y, x ] = source[ x, y ]
[RootSignature( ROOT )]
[numthreads( 256, 1, 1 )]
void Transpose( uint3 id : SV_DispatchThreadID )
{
    uint i = Flat( id );
    if ( i < Anzahl )
    {
        uint posX = i / SizeY;
        uint posY = i - ( posX * SizeY );
        Z[ ( posY * SizeX ) + posX ] = A[ i ];
    }
}

// --------------------------------------------     the MULTIPLYS

[RootSignature( ROOT )]
[numthreads( 256, 1, 1 )]
void MultiplyScalar( uint3 id : SV_DispatchThreadID )
{
    uint i = Flat( id );
    if ( i < Anzahl )
    {
        precise double s = A[ i ] * asdouble( WertLo, WertHi );
        Z[ i ] = s;
    }
}

[RootSignature( ROOT )]
[numthreads( 256, 1, 1 )]
void MultiplySameSize( uint3 id : SV_DispatchThreadID )
{
    uint i = Flat( id );
    if ( i < Anzahl )
    {
        precise double s = A[ i ] * B[ i ];
        Z[ i ] = s;
    }
}

// the heart piece, Falk-scheme like 'Matrix.Multiply': A = m1 [ Kante, SizeY ],
// B = m2 [ SizeX, Kante ], Z = target [ SizeX, SizeY ]; the sum in the order of the CPU.
// Flat over the Anzahl = SizeX * SizeY elements of the target ( since 0.1.1, before 16 x 16
// threads per group with at most 65535 groups per side )
[RootSignature( ROOT )]
[numthreads( 256, 1, 1 )]
void Multiply( uint3 id : SV_DispatchThreadID )
{
    uint i = Flat( id );
    if ( i < Anzahl )
    {
        uint posX = i / SizeY;
        uint posY = i - ( posX * SizeY );
        precise double sum = 0.0L;
        for ( uint zeiger = 0; zeiger < Kante; zeiger++ )
            sum = sum + ( A[ ( zeiger * SizeY ) + posY ] * B[ ( posX * Kante ) + zeiger ] );
        Z[ i ] = sum;
    }
}

// --------------------------------------------     the SIGMOIDS

// the temperature T comes as the value of the constants: asdouble( WertLo, WertHi )
[RootSignature( ROOT )]
[numthreads( 256, 1, 1 )]
void ToSigmoid( uint3 id : SV_DispatchThreadID )
{
    uint i = Flat( id );
    if ( i < Anzahl )
    {
        precise double s = 1.0L / ( 1.0L + ExpDouble( -A[ i ] / asdouble( WertLo, WertHi ) ) );
        Z[ i ] = s;
    }
}

[RootSignature( ROOT )]
[numthreads( 256, 1, 1 )]
void DeriveSigmoid( uint3 id : SV_DispatchThreadID )
{
    uint i = Flat( id );
    if ( i < Anzahl )
    {
        precise double s = A[ i ] * ( 1.0L - A[ i ] ) / asdouble( WertLo, WertHi );
        Z[ i ] = s;
    }
}

// --------------------------------------------     MS_SUM

// one thread sums the squares in the order of the CPU ( bitwise like 'Matrix.MS_Sum' ),
// the root is taken on the CPU
[RootSignature( ROOT )]
[numthreads( 1, 1, 1 )]
void MeanSquare( uint3 id : SV_DispatchThreadID )
{
    precise double sum = 0.0L;
    for ( uint i = 0; i < Anzahl; i++ )
        sum = sum + ( A[ i ] * A[ i ] );
    Z[ 0 ] = sum;
}
